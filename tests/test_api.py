import asyncio
import logging
from threading import Event
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nyaya.api.main import create_app
from nyaya.config import Settings
from nyaya.cost import UnpricedModelError
from nyaya.llm import LLMConfigurationError, LLMError, LLMRateLimitError, PromptBudgetExceeded
from nyaya.models import AskResponse
from nyaya.retrieval.hybrid import IndexNotReadyError


def _app(settings: Settings, service: MagicMock) -> FastAPI:
    settings = settings.model_copy(update={"cache_enabled": False, "rate_limit_enabled": False})
    return create_app(settings, service, agentic_service=service, hybrid_service=service)


def _service() -> MagicMock:
    service = MagicMock()
    service.answer.return_value = AskResponse(
        answer="Fixture answer",
        route="baseline",
        latency_ms=1,
        cost_inr=0,
    )
    return service


def test_health_needs_no_provider_or_index_and_shutdown_closes_resources() -> None:
    service = _service()
    with TestClient(_app(Settings(_env_file=None), service)) as client:
        assert client.get("/health").json() == {"status": "ok", "mode": "agentic"}
    service.answer.assert_not_called()
    service.close.assert_called_once()


def test_default_mode_uses_injected_agent_and_normalizes_input() -> None:
    service = _service()
    with TestClient(_app(Settings(_env_file=None), service)) as client:
        response = client.post("/ask", json={"question": "  A question?  "})
    assert response.status_code == 200
    assert response.json()["route"] == "baseline"
    service.answer.assert_called_once_with("A question?")


@pytest.mark.parametrize("question", ["", "   ", "x" * 4001])
def test_invalid_questions_do_not_call_the_provider(question: str) -> None:
    service = _service()
    with TestClient(_app(Settings(_env_file=None), service)) as client:
        assert client.post("/ask", json={"question": question}).status_code == 422
    service.answer.assert_not_called()


def test_modes_and_fixed_top_k_are_validated() -> None:
    service = _service()
    with TestClient(_app(Settings(_env_file=None), service)) as client:
        assert client.post("/ask?mode=agentic", json={"question": "Question"}).status_code == 200
        assert client.post("/ask?mode=unknown", json={"question": "Question"}).status_code == 422
        assert client.post("/ask", json={"question": "Question", "top_k": 2}).status_code == 422
    service.answer.assert_called_once_with("Question")


@pytest.mark.parametrize(
    "error,status",
    [
        (LLMRateLimitError(5.1), 429),
        (PromptBudgetExceeded("secret"), 413),
        (LLMConfigurationError("secret"), 503),
        (UnpricedModelError("secret"), 503),
        (LLMError("secret"), 502),
        (IndexNotReadyError("secret"), 503),
    ],
)
def test_service_errors_are_sanitized(error: Exception, status: int) -> None:
    service = _service()
    service.answer.side_effect = error
    with TestClient(_app(Settings(_env_file=None), service)) as client:
        response = client.post("/ask", json={"question": "Question"})
    assert response.status_code == status
    assert "secret" not in response.text
    if status == 429:
        assert response.headers["retry-after"] == "6"


def test_cors_allows_the_local_ui() -> None:
    with TestClient(_app(Settings(_env_file=None), _service())) as client:
        response = client.options(
            "/ask",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert response.headers["access-control-allow-origin"] == "http://localhost:8501"


@pytest.mark.asyncio
async def test_slow_generation_does_not_block_health() -> None:
    started, release = Event(), Event()
    service = _service()
    reply = service.answer.return_value

    def blocking_answer(question: str) -> AskResponse:
        started.set()
        release.wait(timeout=5)
        return reply

    service.answer.side_effect = blocking_answer
    transport = httpx.ASGITransport(app=_app(Settings(_env_file=None), service))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        post = asyncio.create_task(client.post("/ask", json={"question": "Question"}))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            health = await asyncio.wait_for(client.get("/health"), timeout=1)
            assert health.status_code == 200
        finally:
            release.set()
        assert (await post).status_code == 200


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_unexpected_errors_are_logged_without_question_text_or_message(
    path: str, caplog: pytest.LogCaptureFixture
) -> None:
    service = _service()
    service.answer.side_effect = RuntimeError("leak: My confidential question")
    with caplog.at_level(logging.WARNING, logger="nyaya.api.main"):
        with TestClient(_app(Settings(_env_file=None), service)) as client:
            response = client.post(path, json={"question": "My confidential question"})
    assert "confidential" not in response.text
    failures = [r for r in caplog.records if hasattr(r, "request_metrics")]
    failure = next(r for r in failures if r.request_metrics.get("error_type"))
    metrics = failure.request_metrics
    assert failure.levelno == logging.ERROR
    assert metrics["error_type"] == "RuntimeError"
    assert metrics["route"] == path
    assert metrics["mode"] == "agentic"
    assert len(metrics["request_id"]) >= 8
    assert "service.answer" in metrics["traceback"] or "process_captured" in metrics["traceback"]
    assert "confidential" not in caplog.text
    assert "confidential" not in str(metrics)
