"""Offline tests for cross-arm pacing and 429 response headers."""

from types import SimpleNamespace

from shipharness.runner.pacing import GroqCallPacer, retry_after_seconds


def test_minimum_time_between_calls():
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    pacer = GroqCallPacer(20.0, clock=lambda: now[0], sleep=sleep)
    pacer.acquire()
    pacer.acquire()
    pacer.acquire()
    assert sleeps == [20.0, 20.0]
    assert now[0] == 140.0


def test_defer_after_429():
    now = [100.0]

    def sleep(seconds):
        now[0] += seconds

    pacer = GroqCallPacer(10.0, clock=lambda: now[0], sleep=sleep)
    pacer.acquire()
    pacer.defer(45)
    pacer.acquire()
    assert now[0] == 145.0


def test_retry_after_header():
    err = RuntimeError("response body must not be inspected")
    err.response = SimpleNamespace(headers={"retry-after": "37"})
    assert retry_after_seconds(err) == 37.0


def test_invalid_retry_header_is_ignored():
    err = RuntimeError()
    err.response = SimpleNamespace(headers={"retry-after": "not-a-number"})
    assert retry_after_seconds(err) is None


def test_zero_interval_preserves_original_behavior():
    sleeps = []
    pacer = GroqCallPacer(0.0, sleep=sleeps.append)
    pacer.acquire()
    pacer.acquire()
    assert not sleeps
