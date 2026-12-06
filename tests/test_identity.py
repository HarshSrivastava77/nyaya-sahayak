from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from starlette.requests import Request

from nyaya.api.identity import rate_identity, trusted_visitor
from nyaya.api.main import create_app
from nyaya.config import Settings
from nyaya.models import AskResponse


def test_unsigned_forwarding_cannot_select_a_rate_identity() -> None:
    settings = Settings(_env_file=None, ui_proxy_key="s" * 48)
    assert trusted_visitor({"X-Nyaya-Client-IP": "1.2.3.4"}, settings) is None
    assert (
        trusted_visitor({"X-Nyaya-Client-IP": "1.2.3.4", "X-Nyaya-Proxy-Key": "wrong"}, settings)
        is None
    )
    request = Request(
        {"type": "http", "client": ("10.0.0.1", 1), "headers": [(b"x-forwarded-for", b"1.2.3.4")]}
    )
    assert rate_identity(request, settings) == "10.0.0.1"


def test_trusted_ui_visitors_have_separate_limits_shared_by_both_endpoints() -> None:
    settings = Settings(
        _env_file=None,
        ui_proxy_key="s" * 48,
        cache_enabled=False,
        rate_limit="1/hour",
        rate_limit_storage_uri="memory://",
    )
    service = MagicMock()
    service.answer.return_value = AskResponse(
        answer="Fixture", route="out_of_scope", latency_ms=1, cost_inr=0
    )
    with TestClient(create_app(settings, service, agentic_service=service)) as client:
        first = {"X-Nyaya-Proxy-Key": "s" * 48, "X-Nyaya-Client-IP": "192.0.2.1"}
        second = first | {"X-Nyaya-Client-IP": "192.0.2.2"}
        assert client.post("/ask", headers=first, json={"question": "Question"}).status_code == 200
        assert client.post("/ask", headers=second, json={"question": "Question"}).status_code == 200
        assert (
            client.post("/ask/stream", headers=first, json={"question": "Question"}).status_code
            == 429
        )
