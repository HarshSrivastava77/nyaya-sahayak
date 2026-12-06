from collections.abc import Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nyaya.api.schemas import StreamEvent
from nyaya.models import AskResponse
from nyaya.ui.client import ApiClient


def test_chat_renders_streamed_response_and_preserves_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pytest is not a REPL; avoid Streamlit scanning every mounted module path.
    monkeypatch.setattr("streamlit.env_util.is_repl", lambda: False)

    def stream(self: ApiClient, question: str, mode: str) -> Iterator[StreamEvent]:
        yield StreamEvent(event="token", text="Fixture response")
        yield StreamEvent(
            event="final",
            response=AskResponse(
                answer="Fixture response",
                route="out_of_scope",
                latency_ms=10,
                cost_inr=0,
            ),
        )

    monkeypatch.setattr(ApiClient, "stream", stream)
    app = AppTest.from_file(Path("ui/app.py").resolve()).run(timeout=15)
    assert not app.exception
    app.chat_input[0].set_value("A fixture question?").run(timeout=15)
    assert not app.exception
    assert len(app.session_state["messages"]) == 2
    assert app.session_state["messages"][1]["content"] == "Fixture response"
    app.run(timeout=15)
    assert len(app.session_state["messages"]) == 2
