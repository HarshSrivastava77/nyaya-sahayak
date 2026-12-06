from typing import Literal

from nyaya.models import AskResponse, DomainModel, TraceEvent

Mode = Literal["baseline", "hybrid", "agentic"]


class HealthResponse(DomainModel):
    status: Literal["ok"] = "ok"
    mode: Mode = "agentic"


class StreamError(DomainModel):
    status_code: int
    detail: str
    retry_after: str | None = None


class StreamEvent(DomainModel):
    event: Literal["start", "progress", "token", "final", "error"]
    text: str | None = None
    progress: TraceEvent | None = None
    response: AskResponse | None = None
    error: StreamError | None = None

    def encode(self) -> str:
        return f"event: {self.event}\ndata: {self.model_dump_json(exclude_none=True)}\n\n"
