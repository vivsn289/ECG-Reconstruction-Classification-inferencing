# tests/test_llm_client.py
#
# GeminiClient throttling / backoff / daily-quota stop / no-fallback / cache,
# with a fake SDK client (no network, no key needed).

import types as _t

import pytest

from google.genai import errors


def _err(code, details):
    e = errors.ClientError.__new__(errors.ClientError)
    e.code, e.details, e.status, e.message = code, details, "RESOURCE_EXHAUSTED", "quota"
    e.response_json = details
    return e


MINUTE = {"error": {"details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "10"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"}]}}
DAY = {"error": {"details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "250"}]}]}}


def _resp(model="gemini-3.6-flash", finish="STOP", text="hello [E1]."):
    from google.genai import types
    return _t.SimpleNamespace(
        text=text, model_version=model, response_id="r1", prompt_feedback=None,
        candidates=[_t.SimpleNamespace(finish_reason=getattr(types.FinishReason, finish))],
        usage_metadata=_t.SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                          thoughts_token_count=7, total_token_count=22))


class _FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def generate_content(self, **kw):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    from src_ecg_1d.generation import llm_client as L
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    c = L.GeminiClient(cache_dir=str(tmp_path), verify_version=False, rpm=600, backoff_base_s=0.01)
    return c


def test_classify_429():
    from src_ecg_1d.generation.llm_client import classify_429
    m, d = classify_429(_err(429, MINUTE)), classify_429(_err(429, DAY))
    assert not m["daily"] and m["retry_delay_s"] == 2.0 and m["quota_values"] == ["10"]
    assert d["daily"] and d["quota_values"] == ["250"]


def test_backoff_then_success_and_cache(client):
    client.client = _t.SimpleNamespace(models=_FakeModels([_err(429, MINUTE), _resp()]))
    r = client.generate("sys", "user")
    assert r.text == "hello [E1]." and r.usage["thinking_tokens"] == 7 and not r.cached
    assert client.client.models.calls == 2 and len(client.quota_events) == 1
    again = client.generate("sys", "user")                 # served from the cache, no call
    assert again.cached and client.client.models.calls == 2


def test_daily_quota_stops_cleanly(client):
    from src_ecg_1d.generation.llm_client import DailyQuotaExceeded
    client.client = _t.SimpleNamespace(models=_FakeModels([_err(429, DAY)]))
    with pytest.raises(DailyQuotaExceeded):
        client.generate("sys", "user2")
    assert client.client.models.calls == 1                 # never retried


def test_no_silent_fallback_and_truncation(client):
    from src_ecg_1d.generation.llm_client import LLMError
    client.client = _t.SimpleNamespace(models=_FakeModels([_resp(model="gemini-3.5-flash-lite")]))
    with pytest.raises(LLMError, match="no silent fallback"):
        client.generate("sys", "user3")
    client.client = _t.SimpleNamespace(models=_FakeModels([_resp(finish="MAX_TOKENS")]))
    with pytest.raises(LLMError, match="truncated"):
        client.generate("sys", "user4")
