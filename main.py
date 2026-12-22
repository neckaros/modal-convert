# main.py
"""Modal deployment entry point"""
import asyncio
import os
import threading
import modal
from core.storage import ModalStorage, default_state
from core.worker import download_with_resume, transcode_video, detect_encoder_capabilities
from core.api import create_app
from rs_common_interfaces_py import RsVideoTranscodeJobStatus, RsVideoTranscodeStatus, VideoConvertJob
# Modal resources
image = (
    modal.Image.from_registry(
        "jrottenberg/ffmpeg:8.0-nvidia",
        add_python="3.12"
    )
    .dockerfile_commands("ENTRYPOINT []")
    .pip_install("fastapi[standard]", "requests", "rs-common-interfaces-py==0.1.7")
    .add_local_python_source("core")
)

out_vol = modal.Volume.from_name("av1-output", create_if_missing=True, version=2)
progress_kv = modal.Dict.from_name("av1-progress", create_if_missing=True)
capabilities_cache = modal.Dict.from_name("capabilities-cache", create_if_missing=True)

app = modal.App("av1-background-converter", image=image)

# Create storage backend for Modal
storage = ModalStorage(progress_kv, out_vol)

def time_in_ms() -> int:
    """Get current time in milliseconds"""
    return int(asyncio.get_event_loop().time() * 1000)

# Worker function (Modal-decorated)
@app.function(
    image=image,
    gpu="L4",
    volumes={"/vol": out_vol},
    timeout=60 * 60 * 4,
    retries=modal.Retries(
        max_retries=3,  # Retry up to 3 times
        backoff_coefficient=2.0,  # Exponential backoff: 1s, 2s, 4s
        initial_delay=1.0
    )
)
def transcode_worker(job_id: str, job):
    """Modal worker wrapper"""
    current_attempt = int(os.environ.get("MODAL_TASK_ATTEMPT", "0"))
    max_attempts = 4 # Max retries + 1
    try:
        transcode_video(job_id, job, storage)
    except Exception as e:
        print(f"✗ Worker failed on attempt {current_attempt + 1}: {e}")
        
        # Check if this is the final retry
        is_final_attempt = current_attempt >= (max_attempts - 1)
        
        state = storage.get_state(job_id)
        if state:
            if is_final_attempt:
                # All retries exhausted
                state.status = RsVideoTranscodeStatus.FAILED
                print(f"⚠ ALL RETRIES EXHAUSTED for job {job_id}")
                
                # Do cleanup or notification here
                job_dir = storage.get_job_path(job_id)
                storage.delete_directory(job_dir)
            
            storage.set_state(job_id, state)
            storage.commit()
        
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
    import time
    
    RETENTION_HOURS = 24
    cutoff_time = time.time() - (RETENTION_HOURS * 3600)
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
            deleted_count += 1
    
    storage.commit()
    print(f"Cleanup complete. Deleted {deleted_count} files.")

# Cleanup job
@app.function(
    image=image,
    volumes={"/vol": out_vol},
    timeout=60 * 60,
    retries=modal.Retries(
        max_retries=3,  # Retry up to 3 times
        backoff_coefficient=2.0,  # Exponential backoff: 1s, 2s, 4s
        initial_delay=1.0
    )
)
# Create and expose FastAPI app
def process_copy(job_id: str, job: VideoConvertJob):
    """Wrapper that spawns Modal function"""
    current_attempt = int(os.environ.get("MODAL_TASK_ATTEMPT", "0"))
    max_attempts = 4 # Max retries + 1
    print(f"=== Attempt {current_attempt + 1}/{max_attempts} for job {job_id} ===")
    
    try:
        state = storage.get_state(job_id) or default_state(job_id)
        state.status = RsVideoTranscodeStatus.PENDING
        storage.set_state(job_id=job_id, data=state)
        
        dst = storage.get_file_path(job_id, "input")
        success = download_with_resume(url=job.source.url, output_path=dst, job_id=job_id, storage=storage)
        if not success:
            raise Exception(f"Download failed for job {job_id}")
        transcode_worker.spawn(job_id, job)
    except Exception as e:
        print(f"✗ Worker failed on attempt {current_attempt + 1}: {e}")
        
        # Check if this is the final retry
        is_final_attempt = current_attempt >= (max_attempts - 1)
        
        state = storage.get_state(job_id)
        if state:
            if is_final_attempt:
                # All retries exhausted
                state.status = RsVideoTranscodeStatus.FAILED
                print(f"⚠ ALL RETRIES EXHAUSTED for job {job_id}")
                
                # Do cleanup or notification here
                job_dir = storage.get_job_path(job_id)
                storage.delete_directory(job_dir)
            
            storage.set_state(job_id, state)
            storage.commit()
        
        # Re-raise to trigger Modal retry (unless it's the final attempt)
        raise


def worker_func(job_id: str, job: VideoConvertJob):
    """Run worker in background thread"""
    process_copy.spawn(job_id, job)

api = create_app(storage, worker_func,capabilities_func=get_hardware_capabilities,  # GPU detection function
    cache_dict=capabilities_cache, download_url_base="https://arnaud-jezequel--download.modal.run")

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
