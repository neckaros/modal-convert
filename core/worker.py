# core/worker.py
"""Core transcoding logic (shared between Modal and local)"""
import os
import subprocess
import tempfile
import time
import shlex
import json
import math
from collections import deque
from typing import Optional, Dict, List, Set
from dataclasses import dataclass, field
from fastapi import HTTPException
import requests
import ssl

from rs_common_interfaces_py import VideoConvertJob, RsVideoCodec, RsVideoTranscodeStatus, RsVideoTranscodeJobStatus
from .storage import StorageBackend, default_state


@dataclass
class EncoderCapabilities:
    """Available hardware encoders"""
    has_gpu: bool = False
    has_av1_nvenc: bool = False
    has_hevc_nvenc: bool = False
    has_h264_nvenc: bool = False
    # NVENC encoders whose hardware accepts -temporal-aq 1 (probed, not every
    # GPU/encoder pair has it: when it does not, ffmpeg refuses to start)
    temporal_aq_encoders: Set[str] = field(default_factory=set)
    # NVENC encoders whose hardware encodes 10-bit (probed: Maxwell GPUs encode
    # HEVC in 8-bit only, and ffmpeg refuses a 10-bit encode there)
    ten_bit_encoders: Set[str] = field(default_factory=set)
    # NVENC encoders whose hardware uses B-frames as references (probed: Turing
    # and later for HEVC; ffmpeg refuses the encode where it can't)
    b_frame_encoders: Set[str] = field(default_factory=set)
    # False when a probe couldn't tell (timed out, no NVENC session left): what
    # is missing may work, so these are never kept
    complete: bool = True

    def supports_codec(self, codec: RsVideoCodec) -> bool:
        """Check if hardware encoding is available for codec"""
        if codec == RsVideoCodec.AV1:
            return self.has_av1_nvenc
        elif codec == RsVideoCodec.H265:
            return self.has_hevc_nvenc
        elif codec == RsVideoCodec.H264:
            return self.has_h264_nvenc
        return False
    
    def get_encoder(self, codec: RsVideoCodec) -> Optional[str]:
        """Get hardware encoder name if available"""
        if codec == RsVideoCodec.AV1 and self.has_av1_nvenc:
            return "av1_nvenc"
        elif codec == RsVideoCodec.H265 and self.has_hevc_nvenc:
            return "hevc_nvenc"
        elif codec == RsVideoCodec.H264 and self.has_h264_nvenc:
            return "h264_nvenc"
        return None


# Cache capabilities to avoid repeated detection
_cached_capabilities: Optional[EncoderCapabilities] = None


def detect_encoder_capabilities() -> EncoderCapabilities:
    """Detect available hardware encoders by actually testing them"""
    global _cached_capabilities
    
    if _cached_capabilities is not None:
        return _cached_capabilities
    
    caps = EncoderCapabilities()
    
    # Check for NVIDIA GPU first
    print("=== Detecting Encoder Capabilities ===")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            caps.has_gpu = True
            gpu_name = result.stdout.strip()
            print(f"✓ GPU detected: {gpu_name}")
        else:
            print("✗ No GPU detected via nvidia-smi")
            _cached_capabilities = caps
            return caps
    except FileNotFoundError:
        print("✗ nvidia-smi not found")
        _cached_capabilities = caps
        return caps
    except subprocess.TimeoutExpired:
        print("⚠ nvidia-smi timed out: capabilities not kept")
        caps.complete = False
        return caps
    
    # Test each NVENC encoder with the options a job gives it, each optional one
    # added to those that worked: what is kept is a set that encodes together
    print("\nTesting NVENC encoders...")
    try:
        for encoder_name in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
            probe_nvenc_encoder(encoder_name, caps)
    except ProbeInconclusive as e:
        # Used for this job only: the next detection looks again
        print(f"⚠ {e}: capabilities not kept")
        caps.complete = False

    if caps.complete:
        _cached_capabilities = caps

    # Print summary
    print("\n=== Encoder Capabilities Summary ===")
    if caps.has_gpu:
        available = []
        if caps.has_av1_nvenc:
            available.append("AV1")
        if caps.has_hevc_nvenc:
            available.append("HEVC")
        if caps.has_h264_nvenc:
            available.append("H.264")
        
        if available:
            print(f"✓ Hardware encoding available: {', '.join(available)}")
        else:
            print("✗ No working NVENC encoders (GPU present but NVENC failed)")
    else:
        print("ℹ Using CPU encoding only (no GPU detected)")
    
    return caps


class ProbeInconclusive(Exception):
    """A test encode that says nothing about the GPU (timed out, no session left)"""


def probe_nvenc_encoder(encoder_name: str, caps: EncoderCapabilities):
    """Find what an NVENC encoder can do on this GPU, into `caps`"""
    options = [*NVENC_QUALITY_ARGS, *NVENC_ENCODER_ARGS[encoder_name]]
    no_b_frames = NVENC_NO_B_FRAME_ARGS if encoder_name in NVENC_B_FRAME_ENCODERS else []

    if not test_nvenc_encoder(encoder_name, options + no_b_frames):
        print(f"✗ {encoder_name}: Not available or failed")
        return
    setattr(caps, f"has_{encoder_name}", True)
    print(f"✓ {encoder_name}: Working")

    # 10-bit is optional per GPU for HEVC; without it, 8-bit on the GPU
    ten_bit = NVENC_10BIT_ARGS.get(encoder_name)
    if ten_bit:
        if test_nvenc_encoder(encoder_name, options + no_b_frames + ten_bit):
            options += ten_bit
            caps.ten_bit_encoders.add(encoder_name)
            print(f"✓ {encoder_name}: 10-bit supported")
        else:
            print(f"✗ {encoder_name}: 10-bit not supported, 8-bit used")

    if test_nvenc_encoder(encoder_name, options + no_b_frames + NVENC_TEMPORAL_AQ_ARGS):
        options += NVENC_TEMPORAL_AQ_ARGS
        caps.temporal_aq_encoders.add(encoder_name)
        print(f"✓ {encoder_name}: temporal AQ supported")
    else:
        print(f"✗ {encoder_name}: temporal AQ not supported")

    if encoder_name in NVENC_B_FRAME_ENCODERS:
        if test_nvenc_encoder(encoder_name, options + NVENC_B_FRAME_ARGS):
            caps.b_frame_encoders.add(encoder_name)
            print(f"✓ {encoder_name}: B-frames as references supported")
        else:
            print(f"✗ {encoder_name}: B-frames as references not supported")


def test_nvenc_encoder(encoder_name: str, extra_args: Optional[List[str]] = None) -> bool:
    """
    Test if an NVENC encoder actually works by encoding one frame with
    `extra_args`, its options. Raises ProbeInconclusive when it can't tell.
    """
    cmd = [
        "ffmpeg",
        "-v", "error",  # Only show errors
        "-init_hw_device", "cuda=cuda:0",  # Initialize CUDA device
        "-f", "lavfi",
        "-i", "testsrc2=size=256x256:rate=1",  # Simple test pattern
        "-t", "0.1",  # Very short duration
        "-c:v", encoder_name,  # The encoder to test
        *(extra_args or []),
        "-f", "null",  # Don't write output
        "-"  # Output to null
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        raise ProbeInconclusive(f"{encoder_name} test encode timed out")
    except FileNotFoundError:
        print(f"  FFmpeg not found when testing {encoder_name}")
        return False
    except Exception as e:
        print(f"  Unexpected error testing {encoder_name}: {e}")
        return False

    if result.returncode == 0:
        return True
    error = (result.stderr or "").strip()
    # NVENC's answer when every encode session is taken
    if "out of memory" in error.lower():
        raise ProbeInconclusive(f"{encoder_name} test encode found no free session")
    if error:
        print(f"  Error testing {encoder_name}: {error[:100]}")
    return False


def transcode_video(
    job_id: str,
    job: VideoConvertJob,
    storage: StorageBackend,
):
    """Core transcoding function - auto-detects hardware encoding"""
    src = storage.get_file_path(job_id, "input")
    # The download container committed the volume, but the file can take a moment to show up
    for attempt in range(6):
        if storage.file_exists(src):
            break
        print(f"Input file not visible yet (check {attempt + 1}/6), waiting...")
        time.sleep(5)
    else:
        raise HTTPException(status_code=500, detail=f"Error: input file at {src} not found")
    # Detect capabilities once
    caps = detect_encoder_capabilities()
    
    # Update state
    state = storage.get_state(job_id) or default_state(job_id)
    state.status = RsVideoTranscodeStatus.PROCESSING
    state.progress = 0.0
    storage.set_state(job_id, state)
    
    # Set default codec
    if not job.request.codec:
        job.request.codec = RsVideoCodec.AV1
    
    # Determine if we can use hardware encoding
    use_hardware = caps.supports_codec(job.request.codec)
    encoder_name = caps.get_encoder(job.request.codec) if use_hardware else None
    
    print(f"\n=== Starting Job {job_id} ===")
    print(f"Format: {job.request.format}")
    print(f"Codec: {job.request.codec}")
    print(f"CRF: {job.request.crf}")
    print(f"Encoder: {encoder_name or 'CPU (software)'}")
    
    
    # Probe duration
    duration_s = probe_duration(src)
    print(f"Video duration: {duration_s:.2f}s" if duration_s else "Duration unknown")
    
    # Get output path
    dst = storage.get_file_path(job_id, f"output{job.request.format.to_extension()}")
    
    # Probe the streams (audio codecs decide copy vs re-encode)
    media = probe_streams(src)
    if media is None:
        print("Warning: stream probe failed, audio will be re-encoded")
    else:
        print(f"Audio streams: {[(a.codec_name, a.channels) for a in media.audio] or 'none'}")
        print(f"Subtitle streams: {[s.codec_name for s in media.subtitles] or 'none'}")

    # Build FFmpeg command
    cmd = build_ffmpeg_command(job, src, dst, caps, media)

    print(f"\n=== FFmpeg Command ===")
    print(" ".join(shlex.quote(arg) for arg in cmd))

    # Update state - encoding starting
    state.status = RsVideoTranscodeStatus.PROCESSING
    state.progress = 0.0
    storage.set_state(job_id, state)

    # Run FFmpeg
    success = run_ffmpeg_with_progress(cmd, duration_s, job_id, storage)

    # GPU decoding failed (a source NVDEC can't decode falls back to software
    # frames, which scale_cuda refuses): run again, decoding on the CPU. NVENC
    # still encodes; only the decode and the pixel format conversion move.
    if not success and "-hwaccel" in cmd:
        print("\n⚠ Encoding with GPU decoding failed, retrying with CPU decoding")
        cmd = build_ffmpeg_command(job, src, dst, caps, media, gpu_decode=False)
        print(" ".join(shlex.quote(arg) for arg in cmd))
        success = run_ffmpeg_with_progress(cmd, duration_s, job_id, storage)

    if success:
        output_size = os.path.getsize(dst) if os.path.exists(dst) else 0
        print(f"\n✓ Encoding complete: {output_size / (1024*1024):.2f} MB")

        # IMPORTANT: Commit volume so file is visible to other functions
        storage.commit()
        print("✓ Volume committed")
        # Wait a moment for sync (Modal volumes can have slight delay)
        time.sleep(2)
        
        # Verify file is still there after commit
        if os.path.exists(dst):
            print(f"✓ File verified after commit: {dst}")
        else:
            print(f"✗ WARNING: File disappeared after commit!")


        state.status = RsVideoTranscodeStatus.COMPLETED
        state.progress = 1.0
        state.filename = f"output{job.request.format.to_extension()}"
        state.path = dst
        storage.set_state(job_id, state)

    else:
        print("\n✗ Encoding failed")
        state.status = RsVideoTranscodeStatus.FAILED
        storage.set_state(job_id, state)


def probe_duration(path: str) -> Optional[float]:
    """Probe video duration using ffprobe with better error handling"""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if result.returncode == 0:
            duration_str = result.stdout.strip()
            if duration_str and duration_str != "N/A":
                duration = float(duration_str)
                print(f"Probed duration: {duration:.2f}s ({duration/60:.2f} minutes)")
                return duration
            else:
                print(f"Warning: ffprobe returned empty duration")
        else:
            print(f"Warning: ffprobe failed: {result.stderr}")
        
        return None
        
    except subprocess.TimeoutExpired:
        print("Warning: ffprobe timed out")
        return None
    except (ValueError, FileNotFoundError) as e:
        print(f"Warning: Error probing duration: {e}")
        return None



@dataclass
class StreamInfo:
    """One stream of the source, as ffprobe reports it"""
    index: int
    codec_name: str
    channels: int = 0
    sample_rate: int = 0


@dataclass
class VideoInfo:
    """The video stream kept (the first real one, not cover art)"""
    width: int = 0
    height: int = 0
    # Frames per second, None when unknown: the higher of ffprobe's two, as ffmpeg
    # opens the encoder at a variable frame rate's highest
    fps: Optional[float] = None
    # Turned or mirrored by its metadata (a phone's portrait video)
    rotated: bool = False


@dataclass
class MediaStreams:
    """Audio and subtitle streams of the source (the video kept is its first real video stream)"""
    audio: List[StreamInfo] = field(default_factory=list)
    subtitles: List[StreamInfo] = field(default_factory=list)
    video: Optional[VideoInfo] = None


def probe_streams(path: str) -> Optional[MediaStreams]:
    """Probe the video, audio and subtitle streams of a file. None when ffprobe fails."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries",
                "stream=index,codec_type,codec_name,channels,sample_rate,width,height"
                ",r_frame_rate,avg_frame_rate"
                ":stream_disposition=attached_pic:stream_side_data=side_data_type",
                "-of", "json",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode != 0:
            print(f"Warning: ffprobe failed: {result.stderr}")
            return None
        return parse_streams(json.loads(result.stdout))
    except (subprocess.TimeoutExpired, ValueError, FileNotFoundError) as e:
        print(f"Warning: Error probing streams: {e}")
        return None


def parse_int(value) -> int:
    """An integer field of ffprobe's JSON, 0 when missing or not a number ("N/A")"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def parse_rate(rate) -> Optional[float]:
    """ffprobe's "30000/1001" as frames per second, None when unknown ("0/0")"""
    try:
        num, _, den = str(rate or "").partition("/")
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def parse_streams(probe: dict) -> MediaStreams:
    """Turn ffprobe's JSON (-show_entries stream=...) into MediaStreams"""
    media = MediaStreams()
    for position, stream in enumerate(probe.get("streams") or []):
        index = stream.get("index")
        info = StreamInfo(
            index=index if isinstance(index, int) else position,
            codec_name=stream.get("codec_name", "") or "",
            channels=parse_int(stream.get("channels")),
            sample_rate=parse_int(stream.get("sample_rate")),
        )
        if stream.get("codec_type") == "audio":
            # An audio stream ffprobe could not identify (an inactive or
            # encrypted track) has no decoder: mapping it fails the whole job
            if info.codec_name not in ("", "none"):
                media.audio.append(info)
        elif stream.get("codec_type") == "subtitle":
            media.subtitles.append(info)
        elif (
            stream.get("codec_type") == "video"
            and media.video is None
            and not (stream.get("disposition") or {}).get("attached_pic")
        ):
            rates = [parse_rate(stream.get(rate)) for rate in ("r_frame_rate", "avg_frame_rate")]
            media.video = VideoInfo(
                width=parse_int(stream.get("width")),
                height=parse_int(stream.get("height")),
                fps=max((rate for rate in rates if rate), default=None),
                rotated=any(
                    side.get("side_data_type") == "Display Matrix"
                    for side in stream.get("side_data_list") or []
                ),
            )
    return media


# Luma samples of a picture, and per second, at level 5.1 (the same in HEVC and AV1)
LEVEL_51_PICTURE = 8_912_896
LEVEL_51_RATE = 534_773_760
# Longest side at level 5.1: HEVC's √(8 × picture samples); AV1's height cap
# (its width cap, 8192, is then met). Checked on the longest side whichever way
# the video is turned, as ffmpeg applies a rotation.
LEVEL_51_SIDE = {"hevc_nvenc": 8444, "av1_nvenc": 4352}


def fits_level_51(encoder: str, video: Optional[VideoInfo]) -> bool:
    """
    Whether the video fits level 5.1 for `encoder` (up to 4K at 60 fps). NVENC
    counts whole coding blocks and refuses a level too low: sides are rounded up
    to 64, the largest block. False for an unknown size or frame rate, or H.264.
    """
    side = LEVEL_51_SIDE.get(encoder)
    if side is None or video is None or video.width <= 0 or video.height <= 0 or not video.fps:
        return False
    width, height = (-(-size // 64) * 64 for size in (video.width, video.height))
    return (
        width * height <= LEVEL_51_PICTURE
        and width * height * video.fps <= LEVEL_51_RATE
        and max(video.width, video.height) <= side
    )


# Audio codecs each output container can hold as they are (stream copy).
# Anything else is re-encoded to AAC.
_MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "opus", "flac", "alac"}
AUDIO_COPY_CODECS: Dict[str, Set[str]] = {
    ".mp4": _MP4_AUDIO,
    ".m4v": _MP4_AUDIO,
    ".mov": {"aac", "mp3", "ac3", "eac3", "alac"},
    ".mkv": _MP4_AUDIO | {"vorbis", "dts", "truehd", "mp2", "pcm_s16le", "pcm_s24le"},
    ".webm": {"opus", "vorbis"},
}
# Subtitles: MP4/MOV only take text ones (as mov_text). Matroska copies the codecs
# its muxer holds (ffmpeg n8.0 libavformat/matroska.c), converts other text ones
# (mov_text, ...) to SubRip (SSA to ASS) and leaves out other bitmap ones.
TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
MKV_SUBTITLE_CODECS = {
    "subrip", "text", "ass", "webvtt", "dvd_subtitle", "dvb_subtitle",
    "hdmv_pgs_subtitle", "hdmv_text_subtitle", "arib_caption",
}
MOV_FAMILY = {".mp4", ".m4v", ".mov"}

# NVENC quality settings: slowest preset, two full-resolution passes, lookahead
# and adaptive quantization. -rc vbr + -cq N + -b:v 0 is constant-quality mode.
# For HEVC and AV1, the redseat server's settings, so a cq it finds locally means
# the same here.
NVENC_QUALITY_ARGS = [
    "-preset", "p7",
    "-tune", "hq",
    "-rc", "vbr",
    "-multipass", "fullres",
    "-rc-lookahead", "20",
    "-spatial-aq", "1",
    "-aq-strength", "15",
]
NVENC_ENCODER_ARGS = {
    "h264_nvenc": [],
    "hevc_nvenc": ["-refs", "3", "-g", "250"],
    "av1_nvenc": ["-g", "250"],
}
NVENC_TEMPORAL_AQ_ARGS = ["-temporal-aq", "1"]
# B-frames as references, or none: left out, the preset adds its own
NVENC_B_FRAME_ENCODERS = {"hevc_nvenc", "av1_nvenc"}
NVENC_B_FRAME_ARGS = ["-bf", "3", "-b_ref_mode", "middle"]
NVENC_NO_B_FRAME_ARGS = ["-bf", "0"]
# Pixel format fed to NVENC: 10-bit for AV1/HEVC when the GPU encodes it
# (better quality per bit, fewer banding artifacts, even from 8-bit sources),
# else 8-bit; H.264 always 8-bit (10-bit H.264 plays almost nowhere)
NVENC_10BIT_ARGS = {
    "av1_nvenc": ["-pix_fmt", "p010le"],
    "hevc_nvenc": ["-pix_fmt", "p010le", "-profile:v", "main10"],
}
NVENC_PROFILE_10BIT = {"hevc_nvenc": "main10"}
NVENC_PROFILE_8BIT = {"hevc_nvenc": "main", "h264_nvenc": "high"}


def can_copy_audio(audio: StreamInfo, ext: str) -> bool:
    """True when the output container holds this audio stream as it is"""
    if audio.codec_name not in AUDIO_COPY_CODECS.get(ext, set()):
        return False
    # The MP4 muxer refuses MP3 below 16 kHz (not standard, ffmpeg movenc.c)
    if audio.codec_name == "mp3" and ext in (".mp4", ".m4v") and 0 < audio.sample_rate < 16000:
        return False
    return True


def container_accepts(ext: str, codec: Optional[RsVideoCodec]) -> bool:
    """False for a video codec the container's muxer refuses (no codec is AV1)"""
    av1 = codec not in (RsVideoCodec.H264, RsVideoCodec.H265)
    if ext == ".mov":
        return not av1
    if ext == ".webm":
        return av1
    return True


def audio_encode_args(ext: str, stream: str = "", channels: int = 0) -> list:
    """Re-encode an audio stream (`stream`: ":0", all when empty): AAC, Opus in WebM"""
    args = [
        f"-c:a{stream}", "libopus" if ext == ".webm" else "aac",
        f"-b:a{stream}", audio_bitrate(channels),
        f"-ar{stream and ':a' + stream}", "48000",
    ]
    if ext == ".webm":
        # libopus refuses other layouts, as the 5.1(side) of AC3 and DTS
        args += [f"-filter:a{stream}", "aformat=channel_layouts=7.1|5.1|stereo|mono"]
    return args


def audio_bitrate(channels: int) -> str:
    """Bitrate for a re-encoded stream: 192k up to stereo, 64k per channel above"""
    return f"{max(192, 64 * channels)}k"


def build_stream_args(dst: str, media: Optional[MediaStreams], no_audio: bool = False) -> list:
    """
    Output arguments shared by every encoder: stream mapping, audio (copied when
    the container can hold it, else re-encoded), subtitles, container flags, progress
    and destination. Only the first real video stream (not cover art) is kept;
    data streams are never mapped so they cannot make the muxer fail.
    """
    ext = os.path.splitext(dst)[1].lower()
    args = ["-map", "0:V:0"]

    if no_audio:
        args += ["-an"]
    elif media is None:
        # Unknown streams: keep the first audio stream, re-encoded as before
        args += ["-map", "0:a:0?", *audio_encode_args(ext)]
    else:
        for i, audio in enumerate(media.audio):
            args += ["-map", f"0:{audio.index}"]
            if can_copy_audio(audio, ext):
                args += [f"-c:a:{i}", "copy"]
            else:
                args += audio_encode_args(ext, f":{i}", audio.channels)

    if media is not None and media.subtitles:
        if ext == ".mkv":
            kept = [
                s for s in media.subtitles
                if s.codec_name in MKV_SUBTITLE_CODECS or s.codec_name in TEXT_SUBTITLE_CODECS
            ]
            for i, sub in enumerate(kept):
                args += ["-map", f"0:{sub.index}"]
                if sub.codec_name in MKV_SUBTITLE_CODECS:
                    args += [f"-c:s:{i}", "copy"]
                elif sub.codec_name == "ssa":
                    args += [f"-c:s:{i}", "ass"]
                else:
                    args += [f"-c:s:{i}", "srt"]
            args += ["-map", "0:t?", "-c:t", "copy"]
        elif ext in MOV_FAMILY:
            text_subs = [s for s in media.subtitles if s.codec_name in TEXT_SUBTITLE_CODECS]
            for sub in text_subs:
                args += ["-map", f"0:{sub.index}"]
            if text_subs:
                args += ["-c:s", "mov_text"]

    if ext in MOV_FAMILY:
        args += ["-movflags", "+faststart"]
    if ext == ".m4v":
        # ffmpeg picks its iPod muxer for .m4v, which refuses HEVC, AV1 and most
        # audio codecs: write a plain MP4 instead
        args += ["-f", "mp4"]

    args += ["-progress", "pipe:1", dst]
    return args


def build_ffmpeg_command(
    job: VideoConvertJob,
    src: str,
    dst: str,
    caps: EncoderCapabilities,
    media: Optional[MediaStreams] = None,
    gpu_decode: bool = True,
) -> list:
    """Build FFmpeg command based on job configuration and capabilities"""
    
    codec = job.request.codec
    crf = job.request.crf
    stream_args = build_stream_args(dst, media, job.request.no_audio)
    mov_family = os.path.splitext(dst)[1].lower() in MOV_FAMILY
    
    # Try hardware encoding first
    nvenc = None
    if codec == RsVideoCodec.AV1 and caps.has_av1_nvenc:
        nvenc, default_cq = "av1_nvenc", 32
    elif codec == RsVideoCodec.H265 and caps.has_hevc_nvenc:
        nvenc, default_cq = "hevc_nvenc", 28
    elif codec == RsVideoCodec.H264 and caps.has_h264_nvenc:
        nvenc, default_cq = "h264_nvenc", 23
    if nvenc:
        # Frames kept on the GPU are never rotated and the output loses the
        # rotation: decoded on the CPU, ffmpeg applies it
        if media and media.video and media.video.rotated:
            gpu_decode = False
        return build_nvenc_command(
            src, nvenc, crf or default_cq, stream_args,
            temporal_aq=nvenc in caps.temporal_aq_encoders,
            ten_bit=nvenc in caps.ten_bit_encoders,
            gpu_decode=gpu_decode,
            mov_family=mov_family,
            b_frames=nvenc in caps.b_frame_encoders,
            level_51=fits_level_51(nvenc, media.video if media else None),
        )
    
    # Fallback to CPU encoding
    if codec == RsVideoCodec.H265:
        return build_cpu_hevc_command(src, crf or 28, stream_args, mov_family)
    elif codec == RsVideoCodec.H264:
        return build_cpu_h264_command(src, crf or 23, stream_args)
    else:
        # AV1, also the default
        return build_cpu_av1_command(src, crf or 32, stream_args)


def build_nvenc_command(
    src: str,
    encoder: str,
    cq: int,
    stream_args: list,
    temporal_aq: bool = False,
    gpu_decode: bool = True,
    mov_family: bool = True,
    ten_bit: bool = False,
    b_frames: bool = False,
    level_51: bool = False,
) -> list:
    """
    Build NVENC hardware encoding command.

    gpu_decode: decode with NVDEC and convert the pixel format on the GPU
    (scale_cuda). Otherwise decode and convert on the CPU; NVENC uploads the
    frames itself. The CPU path is the retry for sources NVDEC can't decode.

    level_51: the video fits level 5.1 (fits_level_51). Without a level NVENC
    picks the lowest the picture allows (4 for 1080p) and caps the bitrate to it
    (12 Mb/s), whatever cq; 5.1 caps at 40 Mb/s and is what 4K players decode.
    A video beyond it gets the level NVENC picks (it refuses 5.1 then).
    """
    ten_bit = ten_bit and encoder in NVENC_10BIT_ARGS
    pix_fmt = "p010le" if ten_bit else "nv12"
    profiles = NVENC_PROFILE_10BIT if ten_bit else NVENC_PROFILE_8BIT
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-y"]
    if gpu_decode:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        video_filter = f"scale_cuda=format={pix_fmt}"
    else:
        video_filter = f"format={pix_fmt}"
    cmd += ["-i", src, "-vf", video_filter, "-c:v", encoder, *NVENC_QUALITY_ARGS]
    cmd += NVENC_ENCODER_ARGS[encoder]
    if temporal_aq:
        cmd += NVENC_TEMPORAL_AQ_ARGS
    cmd += ["-cq", str(cq), "-b:v", "0"]
    if encoder in profiles:
        cmd += ["-profile:v", profiles[encoder]]
    if level_51:
        cmd += ["-level", "5.1"]
    if encoder in NVENC_B_FRAME_ENCODERS:
        cmd += NVENC_B_FRAME_ARGS if b_frames else NVENC_NO_B_FRAME_ARGS
    if encoder == "hevc_nvenc" and mov_family:
        # hvc1 tag: what Apple players need to play HEVC in MP4/MOV
        cmd += ["-tag:v", "hvc1"]
    return cmd + stream_args


def build_cpu_av1_command(src: str, crf: int, stream_args: list) -> list:
    """Build CPU AV1 encoding command (SVT-AV1), 10-bit"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libsvtav1",
        "-crf", str(crf),
        "-preset", "6",
        "-svtav1-params", "fast-decode=1",
        "-pix_fmt", "yuv420p10le",
        *stream_args,
    ]


def build_cpu_hevc_command(src: str, crf: int, stream_args: list, mov_family: bool = True) -> list:
    """Build CPU HEVC encoding command (x265), 10-bit"""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libx265",
        "-crf", str(crf),
        "-preset", "medium",
        "-pix_fmt", "yuv420p10le",
        "-profile:v", "main10",
    ]
    if mov_family:
        # hvc1 tag: what Apple players need to play HEVC in MP4/MOV
        cmd += ["-tag:v", "hvc1"]
    return cmd + stream_args


def build_cpu_h264_command(src: str, crf: int, stream_args: list) -> list:
    """Build CPU H.264 encoding command (x264), 8-bit"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        *stream_args,
    ]


def progress_fraction(done: float, total: float) -> float:
    """How far a stage is, from 0 to 1: under 1 until the stage says it ended"""
    return min(0.99, max(0.0, round(done / total, 4)))


def run_ffmpeg_with_progress(
    cmd: list,
    duration_s: Optional[float],
    job_id: str,
    storage: StorageBackend
) -> bool:
    """Run FFmpeg with proper progress tracking using threading"""
    
    import sys
    import threading
    import queue
    
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=0,
    )
    
    last_emit = time.time()
    progress = 0.0
    frame_count = 0
    last_out_time_s = 0
    
    print(f"\n=== Starting FFmpeg Process ===")
    if duration_s:
        print(f"Expected duration: {duration_s:.2f}s")
    
    # Queue to collect lines from both stdout and stderr
    line_queue = queue.Queue()
    # Last stderr lines, printed if ffmpeg fails (its error is at the end)
    stderr_tail: deque = deque(maxlen=30)
    
    def read_stream(stream, stream_name):
        """Read lines from stream and put in queue"""
        try:
            for line in stream:
                line_queue.put((stream_name, line))
        except Exception as e:
            print(f"Error reading {stream_name}: {e}")
        finally:
            stream.close()
    
    # Start threads to read stdout and stderr
    stdout_thread = threading.Thread(target=read_stream, args=(proc.stdout, "stdout"), daemon=True)
    stderr_thread = threading.Thread(target=read_stream, args=(proc.stderr, "stderr"), daemon=True)
    
    stdout_thread.start()
    stderr_thread.start()
    
    print("\n=== Reading FFmpeg Progress ===")
    sys.stdout.flush()
    try:
        state = storage.get_state(job_id) or default_state(job_id)
        state.status = RsVideoTranscodeStatus.PROCESSING
        state.progress = 0.0
        storage.set_state(job_id, state)
        while proc.poll() is None or not line_queue.empty():
            try:
                stream_name, line = line_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            line = line.strip()
            if not line:
                continue
            if stream_name == "stderr":
                stderr_tail.append(line)
            
            # Debug: print all progress-related lines
            if any(x in line for x in ["frame=", "fps=", "time=", "out_time", "progress="]):
                #print(f"[{stream_name}] {line}")
                sys.stdout.flush()
            
            progress_updated = False
            
            # Parse frame count
            if line.startswith("frame="):
                try:
                    frame_str = line.split("=", 1)[1].strip()
                    frame_count = int(frame_str)
                    progress_updated = True
                except (ValueError, IndexError):
                    pass
            
            # Parse out_time_ms
            elif line.startswith("out_time_ms="):
                try:
                    out_time_us_str = line.split("=", 1)[1].strip()
                    out_time_us = int(out_time_us_str)
                    out_time_s = out_time_us / 1_000_000.0
                    last_out_time_s = out_time_s
                    
                    if duration_s and duration_s > 0:
                        progress = progress_fraction(out_time_s, duration_s)
                        progress_updated = True
                        print(f"Progress: {progress:.0%} ({out_time_s:.1f}s / {duration_s:.1f}s)")
                        state.status = RsVideoTranscodeStatus.PROCESSING
                        state.progress = progress
                        storage.set_state(job_id, state)
                        sys.stdout.flush()
                        
                except (ValueError, IndexError):
                    pass
            
            # Parse out_time
            elif line.startswith("out_time="):
                try:
                    time_str = line.split("=", 1)[1].strip()
                    if ":" in time_str and time_str != "N/A":
                        parts = time_str.split(":")
                        hours = int(parts[0])
                        minutes = int(parts[1])
                        seconds = float(parts[2])
                        out_time_s = hours * 3600 + minutes * 60 + seconds
                        last_out_time_s = out_time_s
                        
                        if duration_s and duration_s > 0:
                            progress = progress_fraction(out_time_s, duration_s)
                            progress_updated = True
                            print(f"Progress: {progress:.0%} ({out_time_s:.1f}s / {duration_s:.1f}s)")
                            state.status = RsVideoTranscodeStatus.PROCESSING
                            state.progress = progress
                            storage.set_state(job_id, state)
                            sys.stdout.flush()
                            
                except (ValueError, IndexError):
                    pass
            
            # Update storage
            if progress_updated:
                now = time.time()
                if now - last_emit > 1.0:
                    state.status = RsVideoTranscodeStatus.PROCESSING
                    state.progress = progress

                    storage.set_state(job_id, state)
                    last_emit = now
        
        # Wait for threads to finish
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)
        
        ret = proc.wait()

        # The caller marks the job FAILED: it may still retry another way
        if ret == 0:
            state.status = RsVideoTranscodeStatus.PROCESSING
            state.progress = 1.0
            storage.set_state(job_id, state)
            print(f"\n✓ Encoding complete: {frame_count} frames")
        else:
            while not line_queue.empty():
                stream_name, line = line_queue.get_nowait()
                if stream_name == "stderr" and line.strip():
                    stderr_tail.append(line.strip())
            print(f"\n✗ Encoding failed with code {ret}")
            print("--- ffmpeg stderr (last lines) ---")
            for line in stderr_tail:
                print(line)

        return ret == 0

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Never leave ffmpeg running or unreaped: a retry writes the same output
        if proc.poll() is None:
            proc.kill()
        proc.wait()




def range_is_complete(response, resume_position: int) -> bool:
    """A 416 answer to `Range: bytes=N-` means N is past the end: complete if N is the size."""
    content_range = response.headers.get('Content-Range', '')  # "bytes */<size>"
    try:
        return int(content_range.split('/')[-1]) == resume_position
    except ValueError:
        return False


def download_with_resume(
    url: str,
    output_path: str,
    job_id: str,
    storage: StorageBackend,
    max_retries: int = 3,
    retry_delay: int = 2,
    min_progress_for_reset: int = 10 * 1024 * 1024  # 10MB
) -> bool:
    """Optimized download with resume support.

    Retries reset when meaningful progress (>= min_progress_for_reset) is made
    between errors, so transient SSL failures on large files won't exhaust retries.
    """

    last_error_position = 0
    attempt = 0

    while attempt < max_retries:
        try:
            # Check if partial download exists
            resume_position = 0
            if os.path.exists(output_path):
                resume_position = os.path.getsize(output_path)
                print(f"Found partial download: {resume_position / (1024*1024):.2f} MB")

            headers = {}
            if resume_position > 0:
                headers['Range'] = f'bytes={resume_position}-'
                print(f"Resuming from byte {resume_position}")

            print(f"\n{'Retrying' if attempt > 0 else 'Starting'} download (attempt {attempt + 1}/{max_retries})")

            with requests.get(url, stream=True, timeout=(30, 300), headers=headers) as r:
                if resume_position > 0 and r.status_code == 416 and range_is_complete(r, resume_position):
                    # A previous attempt already downloaded the whole file
                    print("✓ File already fully downloaded")
                    downloaded = resume_position
                else:
                    if resume_position > 0 and r.status_code == 206:
                        print("✓ Resuming download")
                        mode = "ab"
                    elif resume_position > 0 and r.status_code == 200:
                        print("⚠ Server doesn't support resume - restarting")
                        resume_position = 0
                        mode = "wb"
                    elif r.status_code == 200:
                        mode = "wb"
                    else:
                        r.raise_for_status()
                        return False

                    # Get total size
                    if r.status_code == 206:
                        content_range = r.headers.get('Content-Range', '')
                        total_size = int(content_range.split('/')[-1]) if content_range else None
                    else:
                        content_length = r.headers.get('Content-Length')
                        total_size = int(content_length) if content_length else None

                    if total_size:
                        print(f"Total size: {total_size / (1024*1024):.2f} MB")

                    downloaded = resume_position
                    last_update = time.time()
                    last_commit = time.time()
                    last_state_update = time.time()
                    chunk_count = 0

                    chunk_size = 4 * 1024 * 1024  # 4MB chunks

                    with open(output_path, mode, buffering=8 * 1024 * 1024) as f:
                        for chunk in r.iter_content(chunk_size=chunk_size):
                            if chunk_count % 10 == 0 and storage.is_cancelled(job_id):
                                print("✗ Download cancelled by user")
                                return False

                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                                chunk_count += 1

                                now = time.time()

                                # Flush periodically
                                if chunk_count % 25 == 0:  # Every 100MB
                                    f.flush()

                                    # Commit volume every 5 minutes
                                    if now - last_commit > 300:
                                        storage.commit()
                                        print(f"  Volume committed at {downloaded / (1024*1024):.1f} MB")
                                        last_commit = now

                                # Update state every 2 seconds
                                if now - last_state_update > 2.0:
                                    if total_size:
                                        progress = progress_fraction(downloaded, total_size)
                                        mb_downloaded = downloaded / (1024*1024)
                                        mb_total = total_size / (1024*1024)

                                        print(f"Downloaded: {progress:.0%} ({mb_downloaded:.1f} / {mb_total:.1f} MB)")

                                        state = storage.get_state(job_id)
                                        if state:
                                            state.progress = progress
                                            state.status = RsVideoTranscodeStatus.DOWNLOADING
                                            storage.set_state(job_id, state)
                                    else:
                                        mb_downloaded = downloaded / (1024*1024)
                                        print(f"Downloaded: {mb_downloaded:.1f} MB")

                                    last_state_update = now

                                if now - last_update > 5.0:
                                    last_update = now

                        # Final flush INSIDE the with block
                        f.flush()
                        print(f"✓ File written and flushed")

                # File is now safely closed by the with block

            # Final state update and commit
            state = storage.get_state(job_id)
            if state:
                state.progress = 1.0
                state.status = RsVideoTranscodeStatus.DOWNLOADING
                storage.set_state(job_id, state)

            print(f"✓ Download complete: {downloaded / (1024*1024):.2f} MB")
            storage.commit()
            print("✓ Volume committed")

            return True

        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                ssl.SSLError) as e:

            current_position = 0
            if os.path.exists(output_path):
                current_position = os.path.getsize(output_path)

            progress_since_last_error = current_position - last_error_position

            if progress_since_last_error >= min_progress_for_reset:
                print(f"\n⚠ Network error: {e}")
                print(f"  Progress since last error: {progress_since_last_error / (1024*1024):.1f} MB - resetting retry counter")
                attempt = 0
            else:
                attempt += 1
                print(f"\n⚠ Network error (attempt {attempt}/{max_retries}): {e}")

            last_error_position = current_position

            if attempt < max_retries:
                print(f"Downloaded so far: {current_position / (1024*1024):.2f} MB")
                current_delay = min(retry_delay * (2 ** attempt), 30)
                print(f"Waiting {current_delay} seconds before retry...")
                time.sleep(current_delay)
            else:
                print(f"✗ Failed after {max_retries} consecutive attempts without sufficient progress")
                state = storage.get_state(job_id)
                if state:
                    state.status = RsVideoTranscodeStatus.FAILED
                    storage.set_state(job_id, state)
                return False

        except Exception as e:
            print(f"✗ Unexpected error: {e}")
            import traceback
            traceback.print_exc()

            attempt += 1
            if attempt < max_retries:
                current_delay = min(retry_delay * (2 ** attempt), 30)
                time.sleep(current_delay)
            else:
                state = storage.get_state(job_id)
                if state:
                    state.status = RsVideoTranscodeStatus.FAILED
                    storage.set_state(job_id, state)
                return False

    return False
