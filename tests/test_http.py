"""The retry helper's backoff, jitter, retry-after, logging and counting, and the rate limiter."""

import logging

import pytest

from retrieval_eval import http
from retrieval_eval.http import ProviderError, RateLimiter, RequestCount, TransientError, with_retries


def _failing(*errors: Exception):
    queue = list(errors)

    def send():
        if queue:
            raise queue.pop(0)
        return "ok"

    return send


def test_jitter_stays_within_20_percent(monkeypatch):
    monkeypatch.undo()  # the autouse fixture replaces jitter; this test checks the real one
    delays = [http.jitter(10.0) for _ in range(200)]
    assert all(8.0 <= d <= 12.0 for d in delays)
    assert len(set(delays)) > 1


def test_backoff_doubles_and_retry_after_is_honoured_exactly():
    delays: list[float] = []
    send = _failing(TransientError("HTTP 503"), TransientError("HTTP 429", retry_after=7), TransientError("HTTP 500"))
    assert with_retries(send, "Test", sleep=delays.append, spread=lambda d: d * 1.1) == "ok"
    assert delays == pytest.approx([2.2, 7.0, 8.8])  # jitter on backoff only, never on retry-after


def test_every_retry_is_logged_and_counted(caplog):
    count = RequestCount()
    with caplog.at_level(logging.WARNING, logger="retrieval_eval.http"):
        with_retries(_failing(TransientError("returned HTTP 429: slow down")), "Cohere",
                     sleep=lambda _: None, count=count)
    assert (count.n, count.retries) == (2, 1)
    assert caplog.messages == ["Cohere returned HTTP 429: slow down: retry 1 of 4 in 2.0s"]


def test_gives_up_after_the_last_attempt():
    count = RequestCount()
    with pytest.raises(ProviderError, match="gave up after 3 attempts"):
        with_retries(_failing(*[TransientError("HTTP 503")] * 3), "Test", attempts=3,
                     sleep=lambda _: None, count=count)
    assert (count.n, count.retries) == (3, 2)


def test_non_transient_errors_are_not_retried():
    count = RequestCount()
    with pytest.raises(ProviderError):
        with_retries(_failing(ProviderError("HTTP 401")), "Test", sleep=lambda _: None, count=count)
    assert count.n == 1


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_requests():
    clock = FakeClock()
    limiter = RateLimiter(10, clock=clock, sleep=clock.sleep)
    limiter.wait()           # first request: no wait
    clock.now += 2           # the request took 2 seconds
    limiter.wait()           # 4 more seconds to reach the 6-second interval
    clock.now += 10          # a slow request: already past the interval
    limiter.wait()
    assert clock.slept == [4.0]


def test_rate_limiter_paces_retries_too():
    clock = FakeClock()
    limiter = RateLimiter(10, clock=clock, sleep=clock.sleep)
    with_retries(_failing(TransientError("HTTP 429", retry_after=1)), "Test",
                 sleep=clock.sleep, limiter=limiter)
    assert clock.slept == [1.0, 5.0]  # retry-after, then the rest of the 6-second interval
