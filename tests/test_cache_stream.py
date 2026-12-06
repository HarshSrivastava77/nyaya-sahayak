import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from redis import RedisError

from nyaya import llm
from nyaya.api.main import create_app
from nyaya.cache import AnswerCache, CacheEntry, CacheEquivalence
from nyaya.config import Settings
from nyaya.models import AskResponse, TraceEvent


def reply() -> AskResponse:
    return AskResponse(
        answer="Validated answer", route="legal_question", grounded=True, latency_ms=10, cost_inr=0
    )


def test_cache_exact_skips_embeddings_and_semantic_guards_numbers_and_negation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    monkeypatch.setattr("nyaya.cache.Redis.from_url", MagicMock(return_value=client))
    cache = AnswerCache(Settings(_env_file=None))
    vector = MagicMock(return_value=[1.0, 0.0])
    monkeypatch.setattr(cache, "_vector", vector)
    entry = CacheEntry(question="section 318", vector=[1.0, 0.0], response=reply())
    client.get.return_value = entry.model_dump_json()
    assert cache.get("section 318").cached
    vector.assert_not_called()
    client.get.return_value = None
    client.zrange.return_value = ["key"]
    client.mget.return_value = [entry.model_dump_json()]
    equivalent = MagicMock(return_value=CacheEquivalence(equivalent=True))
    monkeypatch.setattr(llm, "chat_json", equivalent)
    assert cache.get("explain section 318").cached
    equivalent.return_value = CacheEquivalence(equivalent=False)
    assert cache.get("attempt section 318") is None
    equivalent.return_value = CacheEquivalence(equivalent=True)
    assert cache.get("section 319") is None
    assert cache.get("not section 318") is None
    cache.put("question", reply().model_copy(update={"route": "out_of_scope"}))
    client.pipeline.assert_not_called()
    cache.put("section 318", reply())
    pipeline = client.pipeline.return_value.__enter__.return_value
    assert pipeline.set.call_args.kwargs["ex"] == 604800
    client.get.side_effect = RedisError("fixture")
    assert cache.get("question") is None


def test_stream_has_progress_validated_tokens_final_and_sanitized_errors() -> None:
    service = MagicMock()

    def answer(question: str, progress=None) -> AskResponse:
        progress(TraceEvent(node="ground"))
        return reply()

    service.answer.side_effect = answer
    config = Settings(_env_file=None, cache_enabled=False, rate_limit_enabled=False)
    with TestClient(create_app(config, service, agentic_service=service)) as client:
        response = client.post("/ask/stream", json={"question": "question"})
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert [event["event"] for event in events] == [
            "start",
            "progress",
            "token",
            "token",
            "final",
        ]
        assert "".join(event.get("text", "") for event in events) == reply().answer
        assert events[-1]["response"]["grounded"]
        service.answer.side_effect = llm.LLMRateLimitError(5)
        response = client.post("/ask/stream", json={"question": "question"})
        assert '"retry_after":"5"' in response.text
        assert "Provider quota reached" in response.text


def test_regular_and_stream_endpoints_share_one_rate_limit() -> None:
    service = MagicMock()
    service.answer.return_value = reply()
    config = Settings(
        _env_file=None, cache_enabled=False, rate_limit="1/hour", rate_limit_storage_uri="memory://"
    )
    with TestClient(create_app(config, service, agentic_service=service)) as client:
        assert client.post("/ask", json={"question": "question"}).status_code == 200
        assert client.post("/ask/stream", json={"question": "question"}).status_code == 429
        assert client.get("/health").status_code == 200
    assert service.answer.call_count == 1
