"""Tests of the state of jobs whose Modal call died (Modal mocked)"""
import asyncio

import modal
import pytest
from rs_common_interfaces_py import RsRequest, RsVideoFormat, RsVideoTranscodeStatus as Status, VideoConvertJob
from rs_common_interfaces_py.conversion import VideoConvertRequest

import main
from core.storage import LocalStorage, default_state
from core.worker import range_is_complete


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A job being encoded, its call checked at every status read"""
    monkeypatch.setattr(main, "storage", LocalStorage(str(tmp_path)))
    monkeypatch.setattr(main, "calls_kv", {"job:copy": "fc-copy", "job:transcode": "fc-transcode"})
    monkeypatch.setattr(main, "attempts_kv", {})
    monkeypatch.setattr(main, "_last_call_check", {})
    monkeypatch.setattr(main, "_dead_calls", {})
    monkeypatch.setattr(main, "CALL_CHECK_INTERVAL_S", 0)
    state = default_state("job")
    state.status = Status.PROCESSING
    main.storage.set_state("job", state)


def call_answers(monkeypatch, *answers):
    """What Modal says of the call, one answer per check: an exception, or None (ended well)"""
    answers = list(answers)

    class Get:
        async def aio(self, timeout):
            answer = answers.pop(0)
            if answer is not None:
                raise answer

    class Call:
        get = Get()

    monkeypatch.setattr(main.modal.FunctionCall, "from_id", lambda call_id: Call())


def read_status(times=1):
    for _ in range(times):
        state = asyncio.run(main.reconcile_state("job", main.storage.get_state("job")))
    return state.status


@pytest.mark.parametrize("death", [
    modal.exception.FunctionTimeoutError("killed"),
    modal.exception.OutputExpiredError(),
    RuntimeError("error of the worker"),
])
def test_a_dead_call_fails_its_job_at_the_second_check(job, monkeypatch, death):
    call_answers(monkeypatch, death, death)
    assert read_status() == Status.PROCESSING
    assert read_status() == Status.FAILED
    assert main.storage.get_state("job").status == Status.FAILED


@pytest.mark.parametrize("answer", [
    modal.exception.TimeoutError(),  # still running
    TimeoutError(),
    modal.exception.ConnectionError("offline"),
    None,
])
def test_a_call_not_known_dead_leaves_its_job(job, monkeypatch, answer):
    call_answers(monkeypatch, answer, answer, answer)
    assert read_status(3) == Status.PROCESSING


def test_one_error_between_good_checks_is_ignored(job, monkeypatch):
    running, error = modal.exception.TimeoutError(), RuntimeError("Modal's API")
    call_answers(monkeypatch, error, running, error, running)
    assert read_status(4) == Status.PROCESSING


def test_only_the_last_attempt_fails_the_job(job):
    for attempt in range(1, main.MAX_ATTEMPTS + 1):
        assert main.storage.get_state("job").status == Status.PROCESSING
        assert main.next_attempt("job", "transcode") == attempt
        main.handle_stage_failure("job", "transcode", attempt, RuntimeError("x"))
    assert main.storage.get_state("job").status == Status.FAILED


@pytest.mark.parametrize("header, complete", [
    ("bytes */100", True),
    ("bytes */200", False),
    ("", False),
])
def test_a_range_past_the_end_means_downloaded_only_at_the_size(header, complete):
    class Answer:
        headers = {"Content-Range": header}

    assert range_is_complete(Answer(), 100) is complete


@pytest.mark.parametrize("before, after", [
    (Status.DOWNLOADING, Status.FAILED),
    (Status.CANCELED, Status.CANCELED),
])
def test_a_download_given_up_is_not_retried(job, monkeypatch, before, after):
    def give_up(url, output_path, job_id, storage):
        state = storage.get_state(job_id)
        state.status = before
        storage.set_state(job_id, state)
        return False

    monkeypatch.setattr(main, "download_with_resume", give_up)
    request = VideoConvertRequest(id="job", format=RsVideoFormat.MP4)
    request = VideoConvertJob(request=request, source=RsRequest(url="http://x"))
    main.process_copy.local("job", request)
    assert main.storage.get_state("job").status == after
