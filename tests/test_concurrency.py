import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nyaya import llm
from nyaya.api.main import create_app
from nyaya.baseline import BaselineService
from nyaya.config import Settings
from nyaya.graph.agent import (
    AgenticService,
    GroundingGrade,
    RelevanceGrade,
    RouteDecision,
)
from nyaya.models import AskResponse, Chunk, TokenUsage
from nyaya.retrieval.rerank import HybridRetriever, Reranker


def run_pair(task: Callable[[], Any]) -> list[Any]:
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(task), pool.submit(task)]
        return [future.result(timeout=10) for future in futures]


def meet(barrier: threading.Barrier) -> None:
    """Both callers must be inside the guarded section at once, or the barrier breaks."""
    barrier.wait()


@pytest.fixture
def cited(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = TokenUsage(prompt_tokens=1, completion_tokens=1)
    monkeypatch.setattr(
        "nyaya.llm.chat",
        lambda *args, **kwargs: ("Fact [Bharatiya Nyaya Sanhita, Section 318]", usage),
    )


def test_agentic_requests_run_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    cited: None,
) -> None:
    source = sample_sources[0]

    def structured(messages: Any, schema: type, **kwargs: Any) -> Any:
        if schema is RouteDecision:
            return RouteDecision(route="legal_question")
        if schema is RelevanceGrade:
            return RelevanceGrade(relevant_ids=[source.id])
        return GroundingGrade(grounded=True)

    monkeypatch.setattr("nyaya.llm.chat_json", structured)
    barrier = threading.Barrier(2, timeout=3)

    def retriever(_query: str, _k: int) -> list[Chunk]:
        meet(barrier)
        return [source]

    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    service = AgenticService(settings, retriever)
    results = run_pair(lambda: service.answer("A legal question"))
    assert all(result.grounded for result in results)


def test_baseline_requests_run_concurrently(
    baseline_settings: Settings, sample_sources: list[Chunk], cited: None
) -> None:
    barrier = threading.Barrier(2, timeout=3)

    def retriever(_query: str, _k: int) -> list[Chunk]:
        meet(barrier)
        return sample_sources[:1]

    service = BaselineService(baseline_settings, retriever=retriever)
    results = run_pair(lambda: service.answer("A legal question"))
    assert all(result.citations for result in results)


def test_reranker_scoring_is_not_serialized(
    baseline_settings: Settings, sample_sources: list[Chunk]
) -> None:
    barrier = threading.Barrier(2, timeout=3)
    model = MagicMock()

    def rerank(_query: str, documents: list[str]) -> list[float]:
        meet(barrier)
        return [1.0] * len(documents)

    model.rerank.side_effect = rerank
    reranker = Reranker(baseline_settings)
    reranker._model = model
    results = run_pair(lambda: reranker.rank("query", sample_sources, 2))
    assert all(len(result) == 2 for result in results)


def test_hybrid_search_is_not_serialized(
    monkeypatch: pytest.MonkeyPatch, baseline_settings: Settings, sample_sources: list[Chunk]
) -> None:
    barrier = threading.Barrier(2, timeout=3)

    def search(*args: Any, **kwargs: Any) -> list[Chunk]:
        meet(barrier)
        return sample_sources

    for name in ("get_client", "DenseEmbedder", "SparseEmbedder"):
        monkeypatch.setattr(f"nyaya.retrieval.rerank.{name}", MagicMock())
    monkeypatch.setattr("nyaya.retrieval.rerank.hybrid_search", search)
    retriever = HybridRetriever(baseline_settings)
    retriever.reranker = MagicMock(rank=lambda query, chunks, k: chunks[:k])
    results = run_pair(lambda: retriever.retrieve("query", 2))
    assert all(len(result) == 2 for result in results)


def test_agent_stops_calling_the_provider_after_the_request_deadline(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    calls: list[str] = []

    def slow_structured(messages: Any, schema: type, **kwargs: Any) -> Any:
        calls.append(schema.__name__)
        time.sleep(0.15)
        if schema is RouteDecision:
            return RouteDecision(route="legal_question")
        return RelevanceGrade(relevant_ids=[sample_sources[0].id])

    monkeypatch.setattr("nyaya.llm.chat_json", slow_structured)
    settings = baseline_settings.model_copy(
        update={"graph_token_budget": 64000, "request_timeout_seconds": 0.1}
    )
    service = AgenticService(settings, lambda _query, _k: sample_sources[:1])
    with pytest.raises(llm.RequestDeadlineExceeded):
        service.answer("A legal question")
    assert calls == ["RouteDecision"]


def test_api_returns_a_safe_504_when_the_request_deadline_passes() -> None:
    release = threading.Event()
    service = MagicMock()

    def slow_answer(_question: str) -> AskResponse:
        release.wait(timeout=5)
        return AskResponse(answer="late", route="baseline", latency_ms=1, cost_inr=0)

    service.answer.side_effect = slow_answer
    settings = Settings(
        _env_file=None,
        cache_enabled=False,
        rate_limit_enabled=False,
        request_timeout_seconds=0.3,
    )
    app = create_app(settings, service, agentic_service=service, hybrid_service=service)
    started = time.monotonic()
    try:
        with TestClient(app) as client:
            response = client.post("/ask", json={"question": "Question"})
    finally:
        release.set()
    assert response.status_code == 504
    assert "late" not in response.text
    assert time.monotonic() - started < 3
