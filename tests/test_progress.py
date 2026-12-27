"""Tests of the progress jobs report: from 0 to 1, a 1 only at the end of a stage"""
import sys

import pytest
from rs_common_interfaces_py import RsVideoTranscodeStatus as Status

from core import worker
from core.storage import LocalStorage, default_state


class RecordedStorage(LocalStorage):
    """Keeps every state written"""

    def __init__(self, path):
        super().__init__(str(path))
        self.written = []

    def set_state(self, job_id, data):
        self.written.append((data.status, data.progress))
        super().set_state(job_id, data)


@pytest.fixture
def storage(tmp_path):
    storage = RecordedStorage(tmp_path)
    storage.set_state("job", default_state("job"))
    storage.written.clear()
    return storage


def test_encoding_reports_from_0_to_1(storage):
    # What ffmpeg's `-progress` prints, 1% of the video first (once read as 100%)
    lines = ["out_time_ms=2000000", "out_time=00:01:40.000000", "out_time_ms=200000000"]
    ffmpeg = [sys.executable, "-c", f"print({chr(10).join(lines)!r})"]
    assert worker.run_ffmpeg_with_progress(ffmpeg, 200.0, "job", storage)
    assert storage.written == [(Status.PROCESSING, p) for p in (0.0, 0.01, 0.5, 0.99, 1.0)]


def test_downloading_reports_from_0_to_1(storage, tmp_path, monkeypatch):
    class Answer:
        status_code = 200
        headers = {"Content-Length": "200"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_content(self, chunk_size):
            yield from (b"x" * 2, b"x" * 98, b"x" * 100)

    class Clock:
        """Each read of the time is 3 s later: every chunk is reported"""
        now = 0

        def time(self):
            self.now += 3
            return self.now

    monkeypatch.setattr(worker.requests, "get", lambda *_, **__: Answer())
    monkeypatch.setattr(worker, "time", Clock())
    assert worker.download_with_resume("http://x", str(tmp_path / "input"), "job", storage)
    assert storage.written == [(Status.DOWNLOADING, p) for p in (0.01, 0.5, 0.99, 1.0)]
