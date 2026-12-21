import pytest


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch):
    """Retry delays are exact in tests; test_http.py checks the jitter itself."""
    monkeypatch.setattr("retrieval_eval.http.jitter", lambda delay: delay)
