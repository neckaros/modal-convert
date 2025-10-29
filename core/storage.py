# core/storage.py
"""Storage abstraction for Modal and local environments"""
from abc import ABC, abstractmethod
import shutil
from typing import Optional, Dict, Any, Iterator
import os
import json
import tempfile
from pathlib import Path
from rs_common_interfaces_py import RsVideoTranscodeJobStatus, RsVideoTranscodeStatus

def default_state(job_id: str) -> RsVideoTranscodeJobStatus:
    """Generate default job state"""
    return RsVideoTranscodeJobStatus(
        id=job_id,
        status=RsVideoTranscodeStatus.PENDING,
        progress=0.0,
        createdAt=0,
        deletedAt=None
    )
class StorageBackend(ABC):
    """Abstract storage for state and files"""
    
    @abstractmethod
    def get_state(self, job_id: str) -> Optional[RsVideoTranscodeJobStatus]:
        """Get job state"""
        pass

    @abstractmethod
    def is_cancelled(self, job_id: str) -> bool:
        """Get job state"""
        pass
    
    
    @abstractmethod
    def set_state(self, job_id: str, data: RsVideoTranscodeJobStatus):
        """Set job state"""
        pass
    
    @abstractmethod
    def list_jobs(self) -> Iterator[str]:
        """List all job IDs"""
        pass
    
    @abstractmethod
    def get_file_path(self, job_id: str, filename: str) -> str:
        """Get path for output file"""
        pass

    @abstractmethod
    def get_job_path(self, job_id: str) -> str:
        """Get path for output file"""
        pass

    @abstractmethod
    def file_exists(self, path: str) -> bool:
        """Check if file exists"""
        pass
    
    @abstractmethod
    def delete_file(self, path: str):
        """Delete a file"""
        pass
    @abstractmethod
    def delete_directory(self, path: str) -> bool:
        """Delete directory and all its contents. Returns True if successful."""
        pass

    @abstractmethod
    def commit(self):
        """Commit changes (no-op for local)"""
        pass
    @abstractmethod
    def refresh(self):
        """Commit changes (no-op for local)"""
        pass

class LocalStorage(StorageBackend):
    """Local filesystem storage"""
    
    def __init__(self, base_dir: str = "./data"):
        self.base_dir = Path(base_dir)
        self.state_dir = self.base_dir / "state"
        self.files_dir = self.base_dir / "files"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
    
    def get_state(self, job_id: str) -> Optional[RsVideoTranscodeJobStatus]:
        state_file = self.state_dir / f"{job_id}.json"
        if not state_file.exists():
            return None
        data = json.loads(state_file.read_text())
        return RsVideoTranscodeJobStatus.model_validate(data)
    
    def is_cancelled(self, job_id: str) -> bool:
        state = self.get_state(job_id=job_id)
        if not state:
            return True
        return state.status == RsVideoTranscodeStatus.CANCELED
        
    
    def set_state(self, job_id: str, data: RsVideoTranscodeJobStatus):
        state_file = self.state_dir / f"{job_id}.json"
        json_str = data.model_dump_json(by_alias=True, indent=2)
        state_file.write_text(json_str)
    
    def list_jobs(self) -> Iterator[str]:
        for f in self.state_dir.glob("*.json"):
            yield f.stem
    
    def get_file_path(self, job_id: str, filename: str) -> str:
        job_dir = self.get_job_path(job_id=job_id)
        return f"{job_dir}/{filename}"
    
    def get_job_path(self, job_id: str) -> str:
        job_dir = self.files_dir / job_id
        job_dir.mkdir(exist_ok=True)
        return str(job_dir)
    
    def file_exists(self, path: str) -> bool:
        return Path(path).exists()
    
    def delete_file(self, path: str):
        p = Path(path)
        if p.exists():
            p.unlink()
            # Remove empty parent directory
            if p.parent.exists() and not any(p.parent.iterdir()):
                p.parent.rmdir()
                
    def delete_directory(self, path: str) -> bool:
        """Delete directory and all its contents"""
        if not os.path.exists(path):
            print(f"Directory doesn't exist: {path}")
            return False
        
        if not os.path.isdir(path):
            print(f"Path is not a directory: {path}")
            return False
        
        try:
            shutil.rmtree(path)
            print(f"✓ Deleted directory: {path}")
            return True
            
        except Exception as e:
            print(f"✗ Failed to delete directory {path}: {e}")
            return False

    def commit(self):
        pass  # No-op for local storage
    def refresh(self):
        pass  # No-op for local storage


class ModalStorage(StorageBackend):
    """Modal Dict + Volume storage"""
    
    def __init__(self, dict_obj, volume_obj, volume_path: str = "/vol"):
        self.dict = dict_obj
        self.volume = volume_obj
        self.volume_path = volume_path
    
    def get_state(self, job_id: str) -> Optional[RsVideoTranscodeJobStatus]:
        """Get job state and deserialize to Pydantic model"""
        data = self.dict.get(job_id)
        if data is None:
            return None
        
        # Convert dict to Pydantic model
        try:
            return RsVideoTranscodeJobStatus.model_validate(data)
        except Exception as e:
            print(f"Error deserializing state for {job_id}: {e}")
            return None

    def is_cancelled(self, job_id: str) -> bool:
        state = self.get_state(job_id=job_id)
        if not state:
            return True
        return state.status == RsVideoTranscodeStatus.CANCELED
        


    def set_state(self, job_id: str, data: RsVideoTranscodeJobStatus):
        """Serialize Pydantic model and save to Dict"""
        # Convert Pydantic model to dict (with aliases for camelCase)
        self.dict[job_id] = data.model_dump(by_alias=True, mode='json')
    
    def list_jobs(self) -> Iterator[str]:
        return iter(self.dict.keys())
    
    def get_file_path(self, job_id: str, filename: str) -> str:
        job_dir = self.get_job_path(job_id=job_id)
        return f"{job_dir}/{filename}"
    
    def get_job_path(self, job_id: str) -> str:
        job_dir = f"{self.volume_path}/{job_id}"
        os.makedirs(job_dir, exist_ok=True)
        return job_dir
    
    def file_exists(self, path: str) -> bool:
        self.volume.reload()
        return os.path.exists(path)
    
    def delete_file(self, path: str):
        if os.path.exists(path):
            os.remove(path)
            job_dir = os.path.dirname(path)
            if os.path.isdir(job_dir) and not os.listdir(job_dir):
                os.rmdir(job_dir)
    
    def delete_directory(self, path: str) -> bool:
        """Delete directory and all its contents from volume"""
        if not os.path.exists(path):
            print(f"Directory doesn't exist: {path}")
            return False
        
        if not os.path.isdir(path):
            print(f"Path is not a directory: {path}")
            return False
        
        try:
            # Remove directory and all contents
            shutil.rmtree(path)
            print(f"✓ Deleted directory: {path}")
            
            # Commit to persist deletion
            self.volume.commit()
            print(f"✓ Volume committed")
            
            return True
            
        except Exception as e:
            print(f"✗ Failed to delete directory {path}: {e}")
            import traceback
            traceback.print_exc()
            return False


    def commit(self):
        self.volume.commit()

        
    def refresh(self):
        self.volume.reload()
