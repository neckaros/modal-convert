# core/api.py
"""FastAPI application (shared between Modal and local)"""
from datetime import datetime
from typing import List, Optional
import uuid
import os
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
import asyncio
import json

from pydantic import BaseModel, ConfigDict, Field
from rs_common_interfaces_py import RsAudio, RsVideoCodec, RsVideoFormat, VideoConvertJob, RsVideoTranscodeJobStatus, RsVideoTranscodeStatus
from .storage import StorageBackend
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
    """Get current time in milliseconds"""
    return int(asyncio.get_event_loop().time() * 1000)
def create_app(storage: StorageBackend, worker_func, capabilities_func=None, 
    cache_dict=None) -> FastAPI:
    """Create FastAPI app with injected storage and worker"""
    
    api = FastAPI(title="RS Video Converter API")

    CACHE_KEY = "gpu_capabilities_cache"
    _memory_cache = None
    
    @api.post("/submit")
    async def submit(job: VideoConvertJob):
        if not job.source or not job.source.url:
            raise HTTPException(status_code=400, detail="Missing 'url'")
        
        job_id = job.request.id
        state = RsVideoTranscodeJobStatus(
                id=job_id,
                status=RsVideoTranscodeStatus.PENDING,
                progress=75.5,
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
        return data
    
    @api.get("/{job_id}/link")
    async def link(job_id: str):
        data = storage.get_state(job_id)
        if not data:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        return {"url": f"/{job_id}/download"}
    
    
    @api.get("/{job_id}/download")
    async def download(job_id: str, background_tasks: BackgroundTasks):
        data = storage.get_state(job_id)
        if not data or data.status != RsVideoTranscodeStatus.COMPLETED:
            raise HTTPException(status_code=404, detail="Not ready")
        
        path = data.path
        name = data.filename
       
        if not path or not name or not storage.file_exists(path):
            raise HTTPException(status_code=404, detail=f"File missing {path} (name {name})")
        
        def file_iter():
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
        mime = RsVideoFormat.from_filename(name).as_mime()
        headers = {"Content-Disposition": f"attachment; filename={name}"}
        background_tasks.add_task(os.unlink, path)
        data.deleted_at = time_in_ms()
        background_tasks.add_task(storage.set_state, job_id, data)
        return StreamingResponse(file_iter(), media_type=mime, headers=headers)
    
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
                payload = json.dumps(data)
                yield f"data: {payload}\n\n"
                
                if data.status in (RsVideoTranscodeStatus.COMPLETED, RsVideoTranscodeStatus.FAILED):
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


