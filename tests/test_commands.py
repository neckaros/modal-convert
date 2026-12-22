"""Tests of the ffmpeg command builders (no ffmpeg needed)"""
import subprocess

from rs_common_interfaces_py import RsVideoCodec, RsVideoFormat, VideoConvertJob
from rs_common_interfaces_py.conversion import VideoConvertRequest

from core import worker
from core.worker import (
    EncoderCapabilities,
    MediaStreams,
    StreamInfo,
    VideoInfo,
    build_ffmpeg_command,
    build_stream_args,
    container_accepts,
    fits_level_51,
    parse_rate,
    parse_streams,
)

L4 = EncoderCapabilities(
    has_gpu=True,
    has_av1_nvenc=True,
    has_hevc_nvenc=True,
    has_h264_nvenc=True,
    temporal_aq_encoders={"hevc_nvenc", "h264_nvenc"},
    ten_bit_encoders={"hevc_nvenc", "av1_nvenc"},
    b_frame_encoders={"hevc_nvenc", "av1_nvenc"},
)
FULL_HD = MediaStreams(video=VideoInfo(width=1920, height=1080, fps=30.0))
CPU_ONLY = EncoderCapabilities()
# A Maxwell GPU (e.g. GTX 980): HEVC NVENC in 8-bit only, no AV1
MAXWELL = EncoderCapabilities(has_gpu=True, has_hevc_nvenc=True, has_h264_nvenc=True)


def job(codec, fmt=RsVideoFormat.MP4, crf=None, no_audio=False):
    request = VideoConvertRequest(id="t", format=fmt, codec=codec, crf=crf, no_audio=no_audio)
    return VideoConvertJob(request=request, source=None)


def value_after(cmd, option):
    return cmd[cmd.index(option) + 1]


def test_parse_streams():
    media = parse_streams({"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "h264"},
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2},
        {"index": 2, "codec_type": "audio", "codec_name": "dts", "channels": 6},
        {"index": 3, "codec_type": "subtitle", "codec_name": "subrip"},
        {"index": 4, "codec_type": "data", "codec_name": "bin_data"},
    ]})
    assert [(a.index, a.codec_name, a.channels) for a in media.audio] == [(1, "aac", 2), (2, "dts", 6)]
    assert [s.codec_name for s in media.subtitles] == ["subrip"]
    assert media.video == VideoInfo(width=0, height=0, fps=None)


def test_parse_streams_keeps_the_first_real_video():
    media = parse_streams({"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "mjpeg", "width": 600,
         "height": 600, "avg_frame_rate": "0/0", "disposition": {"attached_pic": 1}},
        {"index": 1, "codec_type": "video", "codec_name": "h264", "width": 1920,
         "height": 1080, "avg_frame_rate": "30000/1001", "disposition": {"attached_pic": 0}},
        {"index": 2, "codec_type": "video", "codec_name": "h264", "width": 640, "height": 360},
    ]})
    assert (media.video.width, media.video.height) == (1920, 1080)
    assert abs(media.video.fps - 29.97) < 0.01
    assert parse_rate("0/0") is None
    assert parse_rate(None) is None
    assert parse_rate("25") == 25.0
    assert parse_rate("inf") is None


def test_parse_streams_takes_the_highest_frame_rate_and_the_rotation():
    # A phone's variable frame rate: ffmpeg opens the encoder at r_frame_rate
    video = parse_streams({"streams": [
        {"index": 0, "codec_type": "video", "width": 3840, "height": 2160,
         "r_frame_rate": "120/1", "avg_frame_rate": "80/3",
         "side_data_list": [{"side_data_type": "Display Matrix"}]},
    ]}).video
    assert video == VideoInfo(width=3840, height=2160, fps=120.0, rotated=True)
    assert not fits_level_51("hevc_nvenc", video)


def test_parse_streams_survives_odd_fields():
    media = parse_streams({"streams": [
        {"index": 0, "codec_type": "video", "width": "N/A", "height": None, "avg_frame_rate": "inf"},
        {"index": None, "codec_type": "audio", "codec_name": "aac", "channels": "N/A",
         "sample_rate": "N/A"},
        {"index": 2, "codec_type": "subtitle", "codec_name": "subrip"},
    ]})
    assert media.video == VideoInfo()
    assert media.audio == [StreamInfo(index=1, codec_name="aac")]
    assert [s.index for s in media.subtitles] == [2]
    assert parse_streams({"streams": None}) == MediaStreams()


def test_level_51_when_the_video_fits():
    def fits(encoder, width, height, fps=30.0):
        return fits_level_51(encoder, VideoInfo(width=width, height=height, fps=fps))

    for encoder in ("hevc_nvenc", "av1_nvenc"):
        assert fits(encoder, 1920, 1080, 120.0)
        assert fits(encoder, 3840, 2160, 60.0)
        assert fits(encoder, 2160, 3840)
        assert fits(encoder, 4096, 2160, 60.0)
        assert not fits(encoder, 3840, 2160, 120.0)
        assert not fits(encoder, 7680, 4320, 24.0)
        # Few enough samples, but not in whole coding blocks: NVENC refuses 5.1
        assert not fits(encoder, 4098, 2160)
        assert not fits(encoder, 4160, 2142)
    # AV1 caps the height at 4352: a 5120x1440 (or the same video rotated) doesn't fit
    assert fits("hevc_nvenc", 5120, 1440)
    assert not fits("av1_nvenc", 5120, 1440)
    assert not fits("av1_nvenc", 1440, 5120)
    assert not fits("hevc_nvenc", 9000, 900)
    # H.264, or an unknown picture or frame rate: no level
    assert not fits("h264_nvenc", 1920, 1080)
    assert not fits_level_51("hevc_nvenc", None)
    assert not fits("hevc_nvenc", 0, 0)
    assert not fits("hevc_nvenc", 1920, 1080, None)


def test_rotated_video_decoded_on_the_cpu():
    # Frames kept on the GPU are not rotated, and the output would play sideways
    media = MediaStreams(video=VideoInfo(width=1920, height=1080, fps=30.0, rotated=True))
    cmd = build_ffmpeg_command(job(RsVideoCodec.H265), "in", "out.mp4", L4, media)
    assert "-hwaccel" not in cmd
    assert value_after(cmd, "-vf") == "format=p010le"
    assert value_after(cmd, "-c:v") == "hevc_nvenc"


def test_webm_audio_and_refused_containers():
    media = MediaStreams(audio=[
        StreamInfo(index=1, codec_name="opus", channels=2),
        StreamInfo(index=2, codec_name="ac3", channels=6),
    ])
    args = build_stream_args("out.webm", media)
    assert value_after(args, "-c:a:0") == "copy"
    assert value_after(args, "-c:a:1") == "libopus"
    assert value_after(args, "-b:a:1") == "384k"
    assert value_after(args, "-ar:a:1") == "48000"
    assert "aformat" in value_after(args, "-filter:a:1")
    assert value_after(build_stream_args("out.webm", None), "-c:a") == "libopus"
    assert container_accepts(".webm", None)
    assert not container_accepts(".webm", RsVideoCodec.H265)
    assert not container_accepts(".mov", RsVideoCodec.AV1)
    assert container_accepts(".mov", RsVideoCodec.H265)
    assert container_accepts(".mp4", RsVideoCodec.AV1)


def detect_with(monkeypatch, answer):
    """Capabilities found when each test encode answers `answer(encoder, options)`"""
    def run(cmd, **_):
        if cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="GPU", stderr="")
        encoder = value_after(cmd, "-c:v")
        error = answer(encoder, cmd)
        return subprocess.CompletedProcess(cmd, 1 if error else 0, stdout="", stderr=error or "")

    monkeypatch.setattr(worker, "_cached_capabilities", None)
    monkeypatch.setattr(worker.subprocess, "run", run)
    return worker.detect_encoder_capabilities()


def test_probes_try_what_a_job_runs(monkeypatch):
    tried = []

    def everything_works(encoder, cmd):
        tried.append(cmd)
        assert value_after(cmd, "-multipass") == "fullres"
        assert value_after(cmd, "-rc-lookahead") == "20"

    caps = detect_with(monkeypatch, everything_works)
    assert caps.complete and worker._cached_capabilities is caps
    assert caps.b_frame_encoders == {"hevc_nvenc", "av1_nvenc"}
    # The last encode of each has every option kept, together
    last = [cmd for cmd in tried if value_after(cmd, "-c:v") == "hevc_nvenc"][-1]
    for option, value in (("-profile:v", "main10"), ("-temporal-aq", "1"), ("-bf", "3"), ("-refs", "3")):
        assert value_after(last, option) == value


def test_probes_leave_out_what_the_gpu_refuses(monkeypatch):
    def pascal(encoder, cmd):
        if encoder == "av1_nvenc" or "-temporal-aq" in cmd or "-b_ref_mode" in cmd:
            return "Provided device doesn't support required NVENC features"

    caps = detect_with(monkeypatch, pascal)
    assert caps.complete
    assert caps.has_hevc_nvenc and caps.has_h264_nvenc and not caps.has_av1_nvenc
    assert caps.ten_bit_encoders == {"hevc_nvenc"}
    assert not caps.temporal_aq_encoders and not caps.b_frame_encoders


def test_inconclusive_probes_are_not_kept(monkeypatch):
    caps = detect_with(monkeypatch, lambda *_: "OpenEncodeSessionEx failed: out of memory (10)")
    assert not caps.complete
    assert worker._cached_capabilities is None

    def times_out(encoder, cmd):
        raise subprocess.TimeoutExpired(cmd, 10)

    assert not detect_with(monkeypatch, times_out).complete
    assert worker._cached_capabilities is None


def test_av1_nvenc_quality_and_10bit_on_gpu():
    cmd = build_ffmpeg_command(job(RsVideoCodec.AV1, crf=30), "in", "out.mp4", L4, FULL_HD)
    assert cmd[cmd.index("-hwaccel") + 1] == "cuda"
    assert value_after(cmd, "-vf") == "scale_cuda=format=p010le"
    assert value_after(cmd, "-c:v") == "av1_nvenc"
    assert value_after(cmd, "-preset") == "p7"
    assert value_after(cmd, "-tune") == "hq"
    assert value_after(cmd, "-rc") == "vbr"
    assert value_after(cmd, "-multipass") == "fullres"
    assert value_after(cmd, "-rc-lookahead") == "20"
    assert value_after(cmd, "-spatial-aq") == "1"
    assert value_after(cmd, "-aq-strength") == "15"
    assert value_after(cmd, "-cq") == "30"
    assert value_after(cmd, "-b:v") == "0"
    assert value_after(cmd, "-level") == "5.1"
    assert value_after(cmd, "-bf") == "3"
    assert value_after(cmd, "-b_ref_mode") == "middle"
    assert value_after(cmd, "-g") == "250"
    # temporal AQ only where the GPU probe found it
    assert "-temporal-aq" not in cmd
    # No level for an unknown picture
    cmd = build_ffmpeg_command(job(RsVideoCodec.AV1), "in", "out.mp4", L4, MediaStreams())
    assert "-level" not in cmd


def test_hevc_nvenc_main10_temporal_aq_hvc1():
    cmd = build_ffmpeg_command(job(RsVideoCodec.H265), "in", "out.mp4", L4, MediaStreams())
    assert value_after(cmd, "-temporal-aq") == "1"
    assert value_after(cmd, "-profile:v") == "main10"
    assert value_after(cmd, "-tag:v") == "hvc1"
    assert value_after(cmd, "-cq") == "28"
    assert value_after(cmd, "-refs") == "3"
    assert value_after(cmd, "-g") == "250"


def test_h264_nvenc_stays_8bit_high():
    cmd = build_ffmpeg_command(job(RsVideoCodec.H264), "in", "out.mkv", L4, FULL_HD)
    assert value_after(cmd, "-vf") == "scale_cuda=format=nv12"
    assert value_after(cmd, "-profile:v") == "high"
    assert "-level" not in cmd
    assert "-b_ref_mode" not in cmd
    assert "-tag:v" not in cmd
    assert "-movflags" not in cmd


def test_cpu_decode_retry_command():
    cmd = build_ffmpeg_command(
        job(RsVideoCodec.AV1), "in", "out.mp4", L4, MediaStreams(), gpu_decode=False
    )
    assert "-hwaccel" not in cmd
    assert value_after(cmd, "-vf") == "format=p010le"
    assert value_after(cmd, "-c:v") == "av1_nvenc"


def test_cpu_encoders_10bit_for_av1_and_hevc():
    av1 = build_ffmpeg_command(job(RsVideoCodec.AV1), "in", "out.mp4", CPU_ONLY, MediaStreams())
    assert value_after(av1, "-c:v") == "libsvtav1"
    assert value_after(av1, "-pix_fmt") == "yuv420p10le"
    hevc = build_ffmpeg_command(job(RsVideoCodec.H265), "in", "out.mp4", CPU_ONLY, MediaStreams())
    assert value_after(hevc, "-c:v") == "libx265"
    assert value_after(hevc, "-pix_fmt") == "yuv420p10le"
    assert value_after(hevc, "-profile:v") == "main10"
    h264 = build_ffmpeg_command(job(RsVideoCodec.H264), "in", "out.mp4", CPU_ONLY, MediaStreams())
    assert value_after(h264, "-pix_fmt") == "yuv420p"


def test_audio_copied_when_container_holds_it():
    media = MediaStreams(audio=[
        StreamInfo(index=1, codec_name="eac3", channels=6),
        StreamInfo(index=2, codec_name="dts", channels=6),
        StreamInfo(index=3, codec_name="aac", channels=2),
    ])
    args = build_stream_args("out.mp4", media)
    assert args[:2] == ["-map", "0:V:0"]
    assert value_after(args, "-c:a:0") == "copy"
    # MP4 can't hold DTS: AAC, bitrate scaled to the channels
    assert value_after(args, "-c:a:1") == "aac"
    assert value_after(args, "-b:a:1") == "384k"
    assert value_after(args, "-ar:a:1") == "48000"
    assert value_after(args, "-c:a:2") == "copy"
    assert ["-map", "0:1", "-c:a:0"] == args[2:5]
    # Matroska holds DTS
    assert value_after(build_stream_args("out.mkv", media), "-c:a:1") == "copy"


def test_no_audio_and_unknown_streams():
    assert "-an" in build_stream_args("out.mp4", MediaStreams(), no_audio=True)
    # No audio stream in the source: nothing mapped, nothing fails
    args = build_stream_args("out.mp4", MediaStreams())
    assert "-c:a" not in args and not any(a.startswith("-c:a:") for a in args)
    # Probe failed: first audio re-encoded, optional so a silent file still works
    args = build_stream_args("out.mp4", None)
    assert value_after(args, "-map") == "0:V:0"
    assert "0:a:0?" in args and value_after(args, "-c:a") == "aac"


def test_subtitles_per_container():
    media = MediaStreams(subtitles=[
        StreamInfo(index=3, codec_name="subrip"),
        StreamInfo(index=4, codec_name="hdmv_pgs_subtitle"),
    ])
    mkv = build_stream_args("out.mkv", media)
    assert "0:3" in mkv and value_after(mkv, "-c:s:0") == "copy"
    assert "0:4" in mkv and value_after(mkv, "-c:s:1") == "copy"
    mp4 = build_stream_args("out.mp4", media)
    # Only text subtitles go to MP4, as mov_text; bitmap ones are left out
    assert "0:3" in mp4 and "0:4" not in mp4
    assert value_after(mp4, "-c:s") == "mov_text"
    assert value_after(mp4, "-movflags") == "+faststart"
    assert mp4[-3:] == ["-progress", "pipe:1", "out.mp4"]


def test_mkv_converts_subtitles_its_muxer_cannot_hold():
    media = MediaStreams(subtitles=[
        StreamInfo(index=2, codec_name="mov_text"),
        StreamInfo(index=3, codec_name="ssa"),
        StreamInfo(index=4, codec_name="xsub"),
    ])
    mkv = build_stream_args("out.mkv", media)
    # mov_text -> SubRip, SSA -> ASS, an unknown bitmap codec left out
    assert "0:2" in mkv and value_after(mkv, "-c:s:0") == "srt"
    assert "0:3" in mkv and value_after(mkv, "-c:s:1") == "ass"
    assert "0:4" not in mkv


def test_m4v_written_as_plain_mp4():
    media = MediaStreams(audio=[StreamInfo(index=1, codec_name="opus", channels=2)])
    args = build_stream_args("out.m4v", media)
    assert value_after(args, "-f") == "mp4"
    assert value_after(args, "-c:a:0") == "copy"
    assert "-f" not in build_stream_args("out.mp4", media)


def test_low_rate_mp3_reencoded_for_mp4():
    media = MediaStreams(audio=[
        StreamInfo(index=1, codec_name="mp3", channels=1, sample_rate=11025),
        StreamInfo(index=2, codec_name="mp3", channels=2, sample_rate=44100),
    ])
    mp4 = build_stream_args("out.mp4", media)
    assert value_after(mp4, "-c:a:0") == "aac"
    assert value_after(mp4, "-c:a:1") == "copy"
    assert value_after(build_stream_args("out.mkv", media), "-c:a:0") == "copy"


def test_unidentified_audio_skipped():
    media = parse_streams({"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "h264"},
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000"},
        {"index": 2, "codec_type": "audio", "codec_name": "none"},
        {"index": 3, "codec_type": "audio"},
    ]})
    assert [a.index for a in media.audio] == [1]
    assert media.audio[0].sample_rate == 48000


def test_hevc_nvenc_8bit_when_gpu_lacks_10bit():
    cmd = build_ffmpeg_command(job(RsVideoCodec.H265), "in", "out.mp4", MAXWELL, MediaStreams())
    assert value_after(cmd, "-c:v") == "hevc_nvenc"
    assert value_after(cmd, "-vf") == "scale_cuda=format=nv12"
    assert value_after(cmd, "-profile:v") == "main"
    assert "-temporal-aq" not in cmd
    # No B-frames where the probe didn't find them (left out, the preset adds its own)
    assert value_after(cmd, "-bf") == "0"
    assert "-b_ref_mode" not in cmd
