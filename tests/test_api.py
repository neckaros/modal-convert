"""Tests of the HTTP routes the redseat plugin calls (no Modal, no ffmpeg needed)"""
from fastapi.testclient import TestClient

from rs_common_interfaces_py import RsVideoTranscodeStatus as Status

from core.api import create_app
from core.storage import LocalStorage, default_state


def test_capabilities_say_what_the_gpu_encodes():
    cached = {"gpu_capabilities_cache": {"has_h264_nvenc": True, "has_hevc_nvenc": True, "has_av1_nvenc": False}}
    client = TestClient(create_app(None, None, cache_dict=cached))
    answer = client.get("/capabilities")
    assert answer.status_code == 200
    assert answer.json()["videoCodecsHw"] == ["H264", "H265"]


def test_every_route_is_served():
    paths = set(create_app(None, None).openapi()["paths"])
    assert paths == {
        "/submit",
        "/capabilities",
        "/capabilities/cache",
        "/progress/{job_id}/events",
        "/{job_id}/status",
        "/{job_id}/link",
        "/{job_id}/clean",
        "/{job_id}/download",
    }


def test_a_dead_job_ends_its_status_and_its_events(tmp_path):
    storage = LocalStorage(str(tmp_path))
    storage.set_state("job", default_state("job"))

    async def dead(job_id, state):
        state.status = Status.FAILED
        return state

    client = TestClient(create_app(storage, None, status_func=dead))
    assert client.get("/job/status").json()["status"] == "failed"
    events = client.get("/progress/job/events").text.split("\n\n")
    assert '"status":"failed"' in events[0]
