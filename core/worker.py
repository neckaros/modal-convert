# core/worker.py
"""Core transcoding logic (shared between Modal and local)"""
import os
import subprocess
import tempfile
import time
import shlex
from typing import Optional, Dict, Set
from dataclasses import dataclass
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
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("✗ nvidia-smi not found or timed out")
        _cached_capabilities = caps
        return caps
    
    # Test each NVENC encoder with actual encoding
    print("\nTesting NVENC encoders...")
    
    # Test H.264 NVENC
    if test_nvenc_encoder("h264_nvenc"):
        caps.has_h264_nvenc = True
        print("✓ h264_nvenc: Working")
    else:
        print("✗ h264_nvenc: Not available or failed")
    
    # Test HEVC NVENC
    if test_nvenc_encoder("hevc_nvenc"):
        caps.has_hevc_nvenc = True
        print("✓ hevc_nvenc: Working")
    else:
        print("✗ hevc_nvenc: Not available or failed")
    
    # Test AV1 NVENC
    if test_nvenc_encoder("av1_nvenc"):
        caps.has_av1_nvenc = True
        print("✓ av1_nvenc: Working")
    else:
        print("✗ av1_nvenc: Not available or failed")
    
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


def test_nvenc_encoder(encoder_name: str) -> bool:
    """
    Test if an NVENC encoder actually works by encoding a null frame.
    Returns True if encoding succeeds, False otherwise.
    """
    try:
        # Use the command pattern provided by user
        cmd = [
            "ffmpeg",
            "-v", "error",  # Only show errors
            "-init_hw_device", "cuda=cuda:0",  # Initialize CUDA device
            "-f", "lavfi",
            "-i", "testsrc2=size=256x256:rate=1",  # Simple test pattern
            "-t", "0.1",  # Very short duration
            "-c:v", encoder_name,  # The encoder to test
            "-f", "null",  # Don't write output
            "-"  # Output to null
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10
        )
        
        # Success if return code is 0 and no error output
        if result.returncode == 0:
            return True
        else:
            # Log the error for debugging
            if result.stderr:
                print(f"  Error testing {encoder_name}: {result.stderr.strip()[:100]}")
            return False
    
    except subprocess.TimeoutExpired:
        print(f"  Timeout testing {encoder_name}")
        return False
    except FileNotFoundError:
        print(f"  FFmpeg not found when testing {encoder_name}")
        return False
    except Exception as e:
        print(f"  Unexpected error testing {encoder_name}: {e}")
        return False
    
def transcode_video(
    job_id: str,
    job: VideoConvertJob,
    storage: StorageBackend,
):
    """Core transcoding function - auto-detects hardware encoding"""
    src = storage.get_file_path(job_id, "input")
    if not storage.file_exists(src):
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
    
    # Build FFmpeg command
    cmd = build_ffmpeg_command(job, src, dst, caps)
    
    print(f"\n=== FFmpeg Command ===")
    print(" ".join(shlex.quote(arg) for arg in cmd))
    
    # Update state - encoding starting
    state.status = RsVideoTranscodeStatus.PROCESSING
    state.progress = 0.0
    storage.set_state(job_id, state)
    
    # Run FFmpeg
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
        state.progress = 100.0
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



def build_ffmpeg_command(
    job: VideoConvertJob,
    src: str,
    dst: str,
    caps: EncoderCapabilities
) -> list:
    """Build FFmpeg command based on job configuration and capabilities"""
    
    codec = job.request.codec
    crf = job.request.crf
    
    # Try hardware encoding first
    if codec == RsVideoCodec.AV1 and caps.has_av1_nvenc:
        return build_nvenc_command(src, dst, "av1_nvenc", crf or 32, "p4")
    
    elif codec == RsVideoCodec.H265 and caps.has_hevc_nvenc:
        return build_nvenc_command(src, dst, "hevc_nvenc", crf or 28, "p4")
    
    elif codec == RsVideoCodec.H264 and caps.has_h264_nvenc:
        return build_nvenc_command(src, dst, "h264_nvenc", crf or 23, "p4")
    
    # Fallback to CPU encoding
    if codec == RsVideoCodec.AV1:
        return build_cpu_av1_command(src, dst, crf or 32)
    elif codec == RsVideoCodec.H265:
        return build_cpu_hevc_command(src, dst, crf or 28)
    elif codec == RsVideoCodec.H264:
        return build_cpu_h264_command(src, dst, crf or 23)
    else:
        # Default to AV1 CPU
        return build_cpu_av1_command(src, dst, crf or 32)


def build_nvenc_command(src: str, dst: str, encoder: str, crf: int, preset: str) -> list:
    """Build NVENC hardware encoding command"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-hwaccel", "cuda",
        "-hwaccel_output_format", "cuda",
        "-i", src,
        "-c:v", encoder,
        "-preset", preset,
        "-cq", str(crf),
        "-b:v", "0",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        dst,
    ]


def build_cpu_av1_command(src: str, dst: str, crf: int) -> list:
    """Build CPU AV1 encoding command (SVT-AV1)"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libsvtav1",
        "-crf", str(crf),
        "-preset", "6",
        "-svtav1-params", "fast-decode=1",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        dst,
    ]


def build_cpu_hevc_command(src: str, dst: str, crf: int) -> list:
    """Build CPU HEVC encoding command (x265)"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libx265",
        "-crf", str(crf),
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        dst,
    ]


def build_cpu_h264_command(src: str, dst: str, crf: int) -> list:
    """Build CPU H.264 encoding command (x264)"""
    return [
        "ffmpeg", "-hide_banner", "-nostats", "-y",
        "-i", src,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        dst,
    ]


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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=0,
    )
    
    last_emit = time.time()
    pct = 0
    frame_count = 0
    last_out_time_s = 0
    
    print(f"\n=== Starting FFmpeg Process ===")
    if duration_s:
        print(f"Expected duration: {duration_s:.2f}s")
    
    # Queue to collect lines from both stdout and stderr
    line_queue = queue.Queue()
    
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
    state = storage.get_state(job_id) or default_state(job_id)
    state.status = RsVideoTranscodeStatus.PROCESSING
    state.progress = 0.0
    storage.set_state(job_id, state)
    try:
        while proc.poll() is None or not line_queue.empty():
            try:
                stream_name, line = line_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            line = line.strip()
            if not line:
                continue
            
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
                        pct = min(99, max(0, int((out_time_s / duration_s) * 100)))
                        progress_updated = True
                        print(f"Progress: {pct}% ({out_time_s:.1f}s / {duration_s:.1f}s)")
                        state.status = RsVideoTranscodeStatus.PROCESSING
                        state.progress = float(pct)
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
                            pct = min(99, max(0, int((out_time_s / duration_s) * 100)))
                            progress_updated = True
                            print(f"Progress: {pct}% ({out_time_s:.1f}s / {duration_s:.1f}s)")
                            state.status = RsVideoTranscodeStatus.PROCESSING
                            state.progress = float(pct)
                            storage.set_state(job_id, state)
                            sys.stdout.flush()
                            
                except (ValueError, IndexError):
                    pass
            
            # Update storage
            if progress_updated:
                now = time.time()
                if now - last_emit > 1.0:
                    state.status = RsVideoTranscodeStatus.PROCESSING
                    state.progress = float(pct)

                    storage.set_state(job_id, state)
                    last_emit = now
        
        # Wait for threads to finish
        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)
        
        ret = proc.wait()
        
        if ret == 0:                 
            state.status = RsVideoTranscodeStatus.PROCESSING
            state.progress = 100.0
            storage.set_state(job_id, state)
            print(f"\n✓ Encoding complete: {frame_count} frames")
        else:
            state.status = RsVideoTranscodeStatus.FAILED
            storage.set_state(job_id, state)
            print(f"\n✗ Encoding failed with code {ret}")
        
        return ret == 0
        
    except Exception as e:
        state.status = RsVideoTranscodeStatus.FAILED
        storage.set_state(job_id, state)
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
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
                                    download_pct = min(99, int((downloaded / total_size) * 100))
                                    mb_downloaded = downloaded / (1024*1024)
                                    mb_total = total_size / (1024*1024)

                                    print(f"Downloaded: {download_pct}% ({mb_downloaded:.1f} / {mb_total:.1f} MB)")

                                    state = storage.get_state(job_id)
                                    if state:
                                        state.progress = download_pct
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
                state.progress = 100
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
