import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from nyaya.baseline import BaselineService, baseline_answer
from nyaya.config import Settings, get_settings
from nyaya.cost import UnpricedModelError
from nyaya.llm import LLMConfigurationError, LLMError, LLMRateLimitError, PromptBudgetExceeded
from nyaya.models import AskRequest, AskResponse, DomainModel
from nyaya.retrieval.hybrid import IndexNotReadyError


class HealthResponse(DomainModel):
    status: Literal["ok"] = "ok"
    mode: Literal["baseline"] = "baseline"


def create_app(
    settings: Settings | None = None,
    service: BaselineService | None = None,
) -> FastAPI:
    config = settings or get_settings()
    baseline = service or BaselineService(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await run_in_threadpool(baseline.close)

    app = FastAPI(title=config.app_name, lifespan=lifespan)
    app.state.baseline = baseline
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        request: AskRequest,
        mode: Literal["baseline", "agentic"] = Query(default="baseline"),
    ) -> AskResponse:
        if mode == "agentic":
            raise HTTPException(status_code=501, detail="Agentic mode is not implemented yet")
        if request.top_k not in (None, 5):
            raise HTTPException(
                status_code=422, detail="Baseline retrieval uses a fixed top_k of 5"
            )
        try:
            return await run_in_threadpool(baseline_answer, request.question, service=baseline)
        except LLMRateLimitError as error:
            headers = (
                {"Retry-After": str(math.ceil(error.retry_after))}
                if error.retry_after is not None
                else None
            )
            raise HTTPException(
                status_code=429, detail="Provider quota reached; retry later", headers=headers
            ) from None
        except PromptBudgetExceeded:
            raise HTTPException(
                status_code=413, detail="Question and complete sources exceed the prompt budget"
            ) from None
        except (LLMConfigurationError, UnpricedModelError):
            raise HTTPException(
                status_code=503, detail="Check the configured provider key and model prices"
            ) from None
        except LLMError:
            raise HTTPException(status_code=502, detail="Answer provider unavailable") from None
        except (IndexNotReadyError, ValueError, RuntimeError):
            raise HTTPException(
                status_code=503, detail="Local search unavailable; check services and configuration"
            ) from None

    return app


app = create_app()
