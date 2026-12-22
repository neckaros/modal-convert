# core/api.py
"""FastAPI application (shared between Modal and local)"""
from datetime import datetime
from typing import List, Optional
import uuid
import os
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, Response
from fastapi.responses import StreamingResponse
import asyncio
import time

from pydantic import BaseModel, ConfigDict, Field
from rs_common_interfaces_py import RsAudio, RsVideoCodec, RsVideoFormat, VideoConvertJob, RsVideoTranscodeJobStatus, RsVideoTranscodeStatus
from .storage import StorageBackend, default_state
from .worker import container_accepts
from pydantic.alias_generators import to_camel

class RsVideoCapabilities(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True
    )
    
    video_codecs: List[RsVideoCodec] = Field(default_factory=list)
    video_codecs_hw: List[RsVideoCodec] = Field(default_factory=list)
    audio_codecs: List[RsAudio] = Field(default_factory=list)
    video_formats: List[RsVideoFormat] = Field(default_factory=list)
    max_duration: Optional[int] = None  
    max_concurrent_jobs: Optional[int] = None  


def time_in_ms() -> int:
    """Get current wall-clock time in milliseconds"""
    return int(time.time() * 1000)
def create_app(storage: StorageBackend, worker_func, capabilities_func=None,
    cache_dict=None, download_url_base=None, status_func=None) -> FastAPI:
    """Create FastAPI app with injected storage and worker.

    status_func: optional async (job_id, state) -> state, to correct the stored state
    when polled (Modal: fail jobs whose call died without writing a final state).
    """
    
    api = FastAPI(title="RS Video Converter API")

    CACHE_KEY = "gpu_capabilities_cache"
    _memory_cache = None
    
    @api.post("/submit")
    async def submit(job: VideoConvertJob):
        if not job.source or not job.source.url:
            raise HTTPException(status_code=400, detail="Missing 'url'")
        if not container_accepts(job.request.format.to_extension(), job.request.codec):
            raise HTTPException(
                status_code=400,
                detail=f"{job.request.format.name} can't hold {(job.request.codec or RsVideoCodec.AV1).name}",
            )
        
        job_id = job.request.id
        state = RsVideoTranscodeJobStatus(
                id=job_id,
                status=RsVideoTranscodeStatus.PENDING,
                progress=0,
                createdAt=time_in_ms(),
                deletedAt=None
            )
        storage.set_state(job_id, state)
        
        # Call worker (spawns on Modal, runs directly locally)
        worker_func(job_id, job)
        
        return state
    
    @api.get("/{job_id}/status")
    async def status(job_id: str):
        data = storage.get_state(job_id)
        if not data:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        if status_func is not None:
            data = await status_func(job_id, data)
        return data
    
    @api.get("/{job_id}/link")
    async def link(job_id: str):
        data = storage.get_state(job_id)
        infos = await get_file_info(job_id=job_id)
        if not data:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        

        if download_url_base:
            # Modal deployment - use provided base URL
            download_url = f"{download_url_base}?job_id={job_id}"
        else:
            # Local - use the regular download endpoint
            download_url = f"/{job_id}/download"

        print(f"download_url: {download_url}")
        return {"url": download_url, "mime": infos["mime_type"], "size": infos["size"]}
    

    async def get_file_info(job_id: str):
        """Helper to get file info (shared between HEAD and GET)"""
        
        # Get state
        data = storage.get_state(job_id)
        
        if not data:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Check status
        status = data.status
        
        if status == RsVideoTranscodeStatus.CANCELED:
            raise HTTPException(status_code=410, detail="Job was cancelled")
        
        if status == RsVideoTranscodeStatus.FAILED:
            raise HTTPException(status_code=500, detail="Job failed")
        
        if status != RsVideoTranscodeStatus.COMPLETED:
            raise HTTPException(
                status_code=404, 
                detail=f"Not ready, current status: {status}"
            )
        
        # Get file info
        path = data.path
        name = data.filename
        
        if not path:
            raise HTTPException(status_code=404, detail="File path not set")
        if not name:
            raise HTTPException(status_code=404, detail="Filename not set")
        
        # Check if file exists
        if not storage.file_exists(path):
            raise HTTPException(
                status_code=404,
                detail=f"File not found. It may have been deleted."
            )
        
        # Get file size
        file_size = os.path.getsize(path)
        
        # Determine MIME type based on extension
        mime_type = "video/mp4"
        if name.endswith(".mkv"):
            mime_type = "video/x-matroska"
        elif name.endswith(".webm"):
            mime_type = "video/webm"
        
        return {
            "path": path,
            "name": name,
            "size": file_size,
            "mime_type": mime_type
        }

    @api.get("/{job_id}/clean")
    async def clean(job_id: str):
        """Clear all files related to this job"""
        
        try:
            
            data = storage.get_state(job_id) or default_state(job_id)
            fodler_path = storage.get_job_path(job_id)
            storage.delete_directory(fodler_path)
            data.deleted_at = time_in_ms()
            storage.set_state(job_id, data)

            return data
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


    @api.head("/{job_id}/download")
    async def download_head(job_id: str):
        """Get file metadata without downloading (HEAD method)"""
        try:
            info = await get_file_info(job_id)
            
            headers = {
                "Content-Length": str(info["size"]),
                "Content-Type": info["mime_type"],
                "Content-Disposition": f'attachment; filename="{info["name"]}"',
                "Accept-Ranges": "bytes",  # Indicate range requests are supported
                "X-File-Name": info["name"],
                "X-File-Size": str(info["size"]),
            }
            
            return Response(status_code=200, headers=headers)
            
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


    
    
    @api.get("/{job_id}/download")
    async def download_get(job_id: str, request: Request):
        """Download the converted file (GET method) with streaming support"""
        try:
            
            data = storage.get_state(job_id)
            if not data or data.status != RsVideoTranscodeStatus.COMPLETED:
                raise HTTPException(status_code=404, detail="Not ready")
            info = await get_file_info(job_id)
            
            path = info["path"]
            file_size = info["size"]

            print(f"=== Starting download ===")
            print(f"Path: {path}")
            print(f"Size: {file_size} bytes ({file_size / (1024*1024):.2f} MB)")
            
            # Verify file one more time right before streaming
            if not os.path.exists(path):
                raise HTTPException(status_code=404, detail="File vanished before streaming")
            
            actual_size = os.path.getsize(path)
            if actual_size != file_size:
                print(f"WARNING: Size changed! Expected {file_size}, got {actual_size}")
                file_size = actual_size
            
            # Handle range requests for resumable downloads
            range_header = request.headers.get("range")
            
            if range_header:
                # Parse range header (e.g., "bytes=0-1023")
                range_match = range_header.replace("bytes=", "").split("-")
                start = int(range_match[0]) if range_match[0] else 0
                end = int(range_match[1]) if len(range_match) > 1 and range_match[1] else file_size - 1
                
                # Validate range
                if start >= file_size or end >= file_size or start > end:
                    raise HTTPException(
                        status_code=416,
                        detail="Requested range not satisfiable",
                        headers={"Content-Range": f"bytes */{file_size}"}
                    )
                
                length = end - start + 1
                
                def range_file_iter():
                    """Stream a range of the file"""
                    with open(path, "rb") as f:
                        f.seek(start)
                        remaining = length
                        chunk_size = 1024 * 1024  # 1MB chunks
                        
                        while remaining > 0:
                            chunk = f.read(min(chunk_size, remaining))
                            if not chunk:
                                break
                            remaining -= len(chunk)
                            yield chunk
                
                headers = {
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Content-Length": str(length),
                    "Content-Type": info["mime_type"],
                    "Content-Disposition": f'attachment; filename="{info["name"]}"',
                    "Accept-Ranges": "bytes",
                }
                
                return StreamingResponse(
                    range_file_iter(),
                    status_code=206,  # Partial Content
                    headers=headers,
                    media_type=info["mime_type"]
                )
            
            else:
                # Full file streaming
                def file_iter():
                    """Stream the entire file in chunks"""
                    chunk_size = 1024 * 1024  # 1MB chunks
                    
                    with open(path, "rb") as f:
                        while True:
                            chunk = f.read(chunk_size)
                            if not chunk:
                                break
                            yield chunk
                
                headers = {
                    "Content-Length": str(file_size),
                    "Content-Type": info["mime_type"],
                    "Content-Disposition": f'attachment; filename="{info["name"]}"',
                    "Accept-Ranges": "bytes",
                }

                
                return StreamingResponse(
                    file_iter(),
                    status_code=200,
                    headers=headers,
                    media_type=info["mime_type"]
                )
        
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error downloading file: {str(e)}")
    
    @api.get("/progress/{job_id}/events")
    async def sse_progress(job_id: str):
        async def event_gen():
            sent_done = False
            while True:
                data = storage.get_state(job_id) or RsVideoTranscodeJobStatus(
                    id=job_id,
                    status=RsVideoTranscodeStatus.PENDING,
                    progress=0.0,
                    createdAt=time_in_ms(),
                    deletedAt=None
                )
                if status_func is not None:
                    data = await status_func(job_id, data)
                payload = data.model_dump_json(by_alias=True)
                yield f"data: {payload}\n\n"
                
                if data.status in (
                    RsVideoTranscodeStatus.COMPLETED,
                    RsVideoTranscodeStatus.FAILED,
                    RsVideoTranscodeStatus.CANCELED,
                ):
                    if sent_done:
                        break
                    sent_done = True
                
                await asyncio.sleep(1)
        
        return StreamingResponse(event_gen(), media_type="text/event-stream")
    
    @api.get("/capabilities")
    async def get_capabilities():
        """Get available encoder capabilities (two-level cached)"""
        try:
            caps = get_caps()
        except Exception as e:
            raise HTTPException(500, f"Failed to detect capabilities: {e}")
        
        # Build response
        hw_codecs = []
        if caps.has_h264_nvenc:
            hw_codecs.append(RsVideoCodec.H264)
        if caps.has_hevc_nvenc:
            hw_codecs.append(RsVideoCodec.H265)
        if caps.has_av1_nvenc:
            hw_codecs.append(RsVideoCodec.AV1)
        
        return RsVideoCapabilities(
            video_codecs=[RsVideoCodec.H264, RsVideoCodec.H265, RsVideoCodec.AV1],
            video_codecs_hw=hw_codecs,
            audio_codecs=[RsAudio.AAC, RsAudio.MP3],
            video_formats=[RsVideoFormat.MP4, RsVideoFormat.MKV],
        )
    
    @api.delete("/capabilities/cache")
    async def clear_capabilities_cache():
        """Clear both cache levels (forces GPU re-detection on next request)"""
        nonlocal _memory_cache
        
        cleared = []
        
        # Clear memory cache
        if _memory_cache is not None:
            _memory_cache = None
            cleared.append("memory")
        
        # Clear Dict cache
        if cache_dict is not None:
            if cache_dict.get(CACHE_KEY):
                cache_dict.pop(CACHE_KEY, None)
                cleared.append("Modal Dict")
        
        if cleared:
            return {"message": f"Cleared caches: {', '.join(cleared)}"}
        return {"message": "No caches to clear"}
    
    def get_caps():
        """Get capabilities with two-level caching"""
        nonlocal _memory_cache
        
        # Level 1: Check in-memory cache (fastest)
        if _memory_cache is not None:
            print("✓ Using in-memory cached capabilities")
            
            class MemoryCachedCaps:
                has_h264_nvenc = _memory_cache.get("has_h264_nvenc", False)
                has_hevc_nvenc = _memory_cache.get("has_hevc_nvenc", False)
                has_av1_nvenc = _memory_cache.get("has_av1_nvenc", False)
            
            return MemoryCachedCaps()
        
        # Level 2: Check Modal Dict cache (persistent across restarts)
        if cache_dict is not None:
            dict_cached_data = cache_dict.get(CACHE_KEY)
            if dict_cached_data:
                print("✓ Using Modal Dict cached capabilities (warming memory cache)")
                
                # Store in memory cache for next time
                _memory_cache = dict_cached_data
                
                class DictCachedCaps:
                    has_h264_nvenc = dict_cached_data.get("has_h264_nvenc", False)
                    has_hevc_nvenc = dict_cached_data.get("has_hevc_nvenc", False)
                    has_av1_nvenc = dict_cached_data.get("has_av1_nvenc", False)
                
                return DictCachedCaps()
        
        # Cache miss on both levels - detect from GPU (only first time ever)
        print("⚠ Cache miss - detecting capabilities from GPU (one-time operation)...")
        
        if capabilities_func is not None:
            # Modal: remote GPU detection
            hw_caps_dict = capabilities_func.remote()
            
            # Store in both caches
            _memory_cache = hw_caps_dict
            if cache_dict is not None:
                cache_dict[CACHE_KEY] = hw_caps_dict
                print("✓ Cached capabilities in Modal Dict")
            
            class RemoteCaps:
                has_h264_nvenc = hw_caps_dict.get("has_h264_nvenc", False)
                has_hevc_nvenc = hw_caps_dict.get("has_hevc_nvenc", False)
                has_av1_nvenc = hw_caps_dict.get("has_av1_nvenc", False)
            
            return RemoteCaps()
        else:
            # Local: detect on current machine
            from .worker import detect_encoder_capabilities
            caps = detect_encoder_capabilities()
            if not caps.complete:
                # Not kept: the next request looks again
                return caps
            
            # Store in both caches
            caps_dict = {
                "has_h264_nvenc": caps.has_h264_nvenc,
                "has_hevc_nvenc": caps.has_hevc_nvenc,
                "has_av1_nvenc": caps.has_av1_nvenc,
            }
            _memory_cache = caps_dict
            if cache_dict is not None:
                cache_dict[CACHE_KEY] = caps_dict
            
            return caps
    return api


