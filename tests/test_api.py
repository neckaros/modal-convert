"""Tests of the HTTP routes the redseat plugin calls (no Modal, no ffmpeg needed)"""
from fastapi.testclient import TestClient

from core.api import create_app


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
