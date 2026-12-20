"""Tests of the ffmpeg command builders (no ffmpeg needed)"""
from rs_common_interfaces_py import RsVideoCodec, RsVideoFormat, VideoConvertJob
from rs_common_interfaces_py.conversion import VideoConvertRequest

from core.worker import (
    EncoderCapabilities,
    MediaStreams,
    StreamInfo,
    build_ffmpeg_command,
    build_stream_args,
    parse_streams,
)

L4 = EncoderCapabilities(
    has_gpu=True,
    has_av1_nvenc=True,
    has_hevc_nvenc=True,
    has_h264_nvenc=True,
    temporal_aq_encoders={"hevc_nvenc", "h264_nvenc"},
    ten_bit_encoders={"hevc_nvenc", "av1_nvenc"},
)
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


def test_av1_nvenc_quality_and_10bit_on_gpu():
    cmd = build_ffmpeg_command(job(RsVideoCodec.AV1, crf=30), "in", "out.mp4", L4, MediaStreams())
    assert cmd[cmd.index("-hwaccel") + 1] == "cuda"
    assert value_after(cmd, "-vf") == "scale_cuda=format=p010le"
    assert value_after(cmd, "-c:v") == "av1_nvenc"
    assert value_after(cmd, "-preset") == "p7"
    assert value_after(cmd, "-tune") == "hq"
    assert value_after(cmd, "-rc") == "vbr"
    assert value_after(cmd, "-multipass") == "fullres"
    assert value_after(cmd, "-rc-lookahead") == "32"
    assert value_after(cmd, "-spatial-aq") == "1"
    assert value_after(cmd, "-cq") == "30"
    assert value_after(cmd, "-b:v") == "0"
    # temporal AQ only where the GPU probe found it
    assert "-temporal-aq" not in cmd


def test_hevc_nvenc_main10_temporal_aq_hvc1():
    cmd = build_ffmpeg_command(job(RsVideoCodec.H265), "in", "out.mp4", L4, MediaStreams())
    assert value_after(cmd, "-temporal-aq") == "1"
    assert value_after(cmd, "-profile:v") == "main10"
    assert value_after(cmd, "-tag:v") == "hvc1"
    assert value_after(cmd, "-cq") == "28"


def test_h264_nvenc_stays_8bit_high():
    cmd = build_ffmpeg_command(job(RsVideoCodec.H264), "in", "out.mkv", L4, MediaStreams())
    assert value_after(cmd, "-vf") == "scale_cuda=format=nv12"
    assert value_after(cmd, "-profile:v") == "high"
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
