# main.py
"""Modal deployment entry point"""
import os
import time
import modal
from core.storage import ModalStorage, default_state
from core.worker import download_with_resume, transcode_video, detect_encoder_capabilities
from core.api import create_app
from rs_common_interfaces_py import RsVideoTranscodeJobStatus, RsVideoTranscodeStatus, VideoConvertJob
# Modal resources
image = (
    modal.Image.from_registry(
        "jrottenberg/ffmpeg:9.1-nvidia",
        add_python="3.12"
    )
    .dockerfile_commands("ENTRYPOINT []")
    .pip_install("fastapi[standard]", "requests", "rs-common-interfaces-py==0.1.7")
    .add_local_python_source("core")
)

out_vol = modal.Volume.from_name("av1-output", create_if_missing=True, version=2)
progress_kv = modal.Dict.from_name("av1-progress", create_if_missing=True)
capabilities_cache = modal.Dict.from_name("capabilities-cache", create_if_missing=True)
# Per-job bookkeeping kept out of progress_kv (whose keys are job ids):
# attempt counters and the ids of the spawned Modal calls.
attempts_kv = modal.Dict.from_name("av1-attempts", create_if_missing=True)
calls_kv = modal.Dict.from_name("av1-calls", create_if_missing=True)

# Modal retries: max_retries + the first attempt
MAX_ATTEMPTS = 4
RETRIES = modal.Retries(
    max_retries=MAX_ATTEMPTS - 1,
    backoff_coefficient=2.0,  # Exponential backoff: 1s, 2s, 4s
    initial_delay=1.0,
)

app = modal.App("av1-background-converter", image=image)

# Create storage backend for Modal
storage = ModalStorage(progress_kv, out_vol)

def time_in_ms() -> int:
    """Get current wall-clock time in milliseconds"""
    return int(time.time() * 1000)


def next_attempt(job_id: str, stage: str) -> int:
    """Count the attempts of a stage ourselves: Modal does not expose the retry number."""
    key = f"{job_id}:{stage}"
    attempt = int(attempts_kv.get(key, 0)) + 1
    attempts_kv[key] = attempt
    return attempt


def forget_job(job_id: str):
    """Drop the bookkeeping of a job"""
    for stage in ("copy", "transcode"):
        attempts_kv.pop(f"{job_id}:{stage}", None)
        calls_kv.pop(f"{job_id}:{stage}", None)


def fail_job(job_id: str):
    """Mark a job failed and remove its files"""
    state = storage.get_state(job_id) or default_state(job_id)
    state.status = RsVideoTranscodeStatus.FAILED
    storage.set_state(job_id, state)
    storage.delete_directory(storage.get_job_path(job_id))


def handle_stage_failure(job_id: str, stage: str, attempt: int, error: Exception):
    """Mark the job failed when the last Modal retry of a stage fails."""
    print(f"✗ {stage} failed on attempt {attempt}/{MAX_ATTEMPTS}: {error}")
    if attempt < MAX_ATTEMPTS:
        return
    print(f"⚠ ALL RETRIES EXHAUSTED for job {job_id}")
    fail_job(job_id)

# Worker function (Modal-decorated)
@app.function(
    image=image,
    gpu="L4",
    volumes={"/vol": out_vol},
    timeout=60 * 60 * 4,
    retries=RETRIES,
)
def transcode_worker(job_id: str, job):
    """Modal worker wrapper"""
    attempt = next_attempt(job_id, "transcode")
    print(f"=== Transcode attempt {attempt}/{MAX_ATTEMPTS} for job {job_id} ===")
    try:
        transcode_video(job_id, job, storage)
    except Exception as e:
        handle_stage_failure(job_id, "transcode", attempt, e)
        # Re-raise to trigger Modal retry (unless it's the final attempt)
        raise


# GPU function to detect capabilities
@app.function(
    image=image,
    gpu="L4",
    timeout=60,
)
def get_hardware_capabilities() -> dict:
    """Detect hardware encoder capabilities on GPU instance"""
    caps = detect_encoder_capabilities()
    if not caps.complete:
        # The API keeps this answer for good: fail, so the next request looks again
        raise RuntimeError("NVENC test encodes were inconclusive")
    
    return {
        "has_gpu": caps.has_gpu,
        "has_h264_nvenc": caps.has_h264_nvenc,
        "has_hevc_nvenc": caps.has_hevc_nvenc,
        "has_av1_nvenc": caps.has_av1_nvenc,
    }

# Cleanup job
@app.function(
    image=image,
    volumes={"/vol": out_vol},
    schedule=modal.Period(hours=6),
    timeout=60 * 10,
)
def cleanup_old_files():
    """Delete old undownloaded files"""
    RETENTION_HOURS = 24
    cutoff_time = time_in_ms() - (RETENTION_HOURS * 3600 * 1000)
    deleted_count = 0
    
    for job_id in storage.list_jobs():
        data = storage.get_state(job_id)
        if not data:
            continue
        
        status = data.status
        created_at = data.created_at
        already_deleted = data.deleted_at is not None
        
        if (status == RsVideoTranscodeStatus.COMPLETED and
            not already_deleted and created_at < cutoff_time):
            folder_path = storage.get_job_path(job_id)
            storage.delete_directory(folder_path)
            data.deleted_at = time_in_ms()
            storage.set_state(job_id, data)
            forget_job(job_id)
            deleted_count += 1
    
    storage.commit()
    print(f"Cleanup complete. Deleted {deleted_count} files.")

# Download the source on a CPU container, then hand over to the GPU worker
@app.function(
    image=image,
    volumes={"/vol": out_vol},
    timeout=60 * 60,
    retries=RETRIES,
)
def process_copy(job_id: str, job: VideoConvertJob):
    attempt = next_attempt(job_id, "copy")
    print(f"=== Download attempt {attempt}/{MAX_ATTEMPTS} for job {job_id} ===")

    try:
        state = storage.get_state(job_id) or default_state(job_id)
        state.status = RsVideoTranscodeStatus.PENDING
        storage.set_state(job_id=job_id, data=state)

        dst = storage.get_file_path(job_id, "input")
        success = download_with_resume(url=job.source.url, output_path=dst, job_id=job_id, storage=storage)
        if not success:
            # It tried enough times and the job is given up (or cancelled): no Modal retry,
            # which could wake a GPU for a job its client dropped
            if not storage.is_cancelled(job_id):
                fail_job(job_id)
            return

        # Leave "downloading 100%" before the GPU worker starts: it can wait for a GPU.
        state = storage.get_state(job_id) or default_state(job_id)
        state.status = RsVideoTranscodeStatus.QUEUED
        state.progress = 0.0
        storage.set_state(job_id, state)

        call = transcode_worker.spawn(job_id, job)
        calls_kv[f"{job_id}:transcode"] = call.object_id
    except Exception as e:
        handle_stage_failure(job_id, "copy", attempt, e)
        # Re-raise to trigger Modal retry (unless it's the final attempt)
        raise


def worker_func(job_id: str, job: VideoConvertJob):
    """Start the download stage"""
    forget_job(job_id)
    call = process_copy.spawn(job_id, job)
    calls_kv[f"{job_id}:copy"] = call.object_id


TERMINAL_STATUSES = (
    RsVideoTranscodeStatus.COMPLETED,
    RsVideoTranscodeStatus.FAILED,
    RsVideoTranscodeStatus.CANCELED,
)
CALL_CHECK_INTERVAL_S = 30
_last_call_check: dict = {}
_dead_calls: dict = {}


async def call_has_died(call_id: str) -> bool:
    """True when a spawned call ended in error (all retries failed, timeout or crash)."""
    from modal.exception import FunctionTimeoutError, OutputExpiredError
    from modal.exception import TimeoutError as ModalTimeoutError

    try:
        await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        return False  # finished successfully
    except (FunctionTimeoutError, OutputExpiredError):
        return True
    except (ModalTimeoutError, TimeoutError):
        return False  # still queued or running
    except (modal.exception.ConnectionError, OSError) as e:
        print(f"⚠ Could not check call {call_id}: {e}")
        return False
    except Exception as e:
        # The remote exception of the last attempt
        print(f"✗ Call {call_id} failed: {e!r}")
        return True


async def reconcile_state(job_id: str, state: RsVideoTranscodeJobStatus) -> RsVideoTranscodeJobStatus:
    """Fail jobs whose Modal call died without writing a final state.

    A timeout kill or a crash skips the error handling of the workers, which would leave
    the job on its last progress forever. Seen dead by two checks in a row: one may be an
    error of Modal's API.
    """
    if state.status in TERMINAL_STATUSES:
        _last_call_check.pop(job_id, None)
        _dead_calls.pop(job_id, None)
        return state
    now = time.monotonic()
    last_check = _last_call_check.get(job_id)
    if last_check is not None and now - last_check < CALL_CHECK_INTERVAL_S:
        return state
    _last_call_check[job_id] = now

    # The download call ends once it has spawned the transcode: check the latest stage.
    call_id = calls_kv.get(f"{job_id}:transcode") or calls_kv.get(f"{job_id}:copy")
    if not call_id or not await call_has_died(call_id):
        _dead_calls.pop(job_id, None)
        return state
    if _dead_calls.get(job_id) != call_id:
        _dead_calls[job_id] = call_id
        return state

    # Re-read: the worker may have written a final state meanwhile
    state = storage.get_state(job_id) or state
    if state.status not in TERMINAL_STATUSES:
        print(f"⚠ Job {job_id} call {call_id} died without a final state: marking failed")
        fail_job(job_id)
        state = storage.get_state(job_id) or state
    return state


api = create_app(storage, worker_func, capabilities_func=get_hardware_capabilities,  # GPU detection function
    cache_dict=capabilities_cache, download_url_base="https://arnaud-jezequel--download.modal.run",
    status_func=reconcile_state)

@app.function(image=image, volumes={"/vol": out_vol}, timeout=60 * 60)
@modal.asgi_app()
def fastapi_app():
    return api



@app.function(
    image=image,
    volumes={"/vol": out_vol},
    timeout=60 * 20,  # 20 minute timeout for large downloads
    memory=512,  # Less memory needed
)
@modal.fastapi_endpoint(method="GET", label="download")
def download_endpoint(job_id: str):
    """
    Direct download endpoint - serves files without timeout issues.
    Access at: https://[workspace]--av1-background-converter-download.modal.run?job_id=xxx
    """
    from fastapi.responses import FileResponse, JSONResponse
    import os
    
    print(f"=== Download request for job: {job_id} ===")
    
    # Reload volume to see latest files
    out_vol.reload()
    
    # Get job state from Dict
    state_data = progress_kv.get(job_id)
    
    if not state_data:
        print(f"✗ Job not found: {job_id}")
        return JSONResponse(
            content={"error": "Job not found"},
            status_code=404
        )
    
    status = state_data.get("status")
    print(f"Job status: {status}")
    
    if status != "completed":
        return JSONResponse(
            content={"error": f"Job not ready, status: {status}"},
            status_code=404
        )
    
    # Get file info
    file_path = state_data.get("path")
    file_name = state_data.get("filename", "output.mp4")
    
    if not file_path:
        print(f"✗ No file path in state")
        return JSONResponse(
            content={"error": "File path not set"},
            status_code=404
        )
    
    if not os.path.exists(file_path):
        print(f"✗ File not found at: {file_path}")
        return JSONResponse(
            content={"error": "File not found on storage"},
            status_code=404
        )
    
    file_size = os.path.getsize(file_path)
    print(f"✓ Serving file: {file_path} ({file_size / (1024*1024):.2f} MB)")
    
    # FileResponse handles streaming, range requests, etc. automatically
    return FileResponse(
        path=file_path,
        filename=file_name,
        media_type="video/mp4",
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "public, max-age=3600",
        }
    )
