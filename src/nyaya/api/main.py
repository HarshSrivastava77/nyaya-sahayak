import asyncio
import logging
import math
import re
import traceback
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import Event
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from redis import RedisError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool

from nyaya import llm
from nyaya.api.identity import rate_identity
from nyaya.api.schemas import HealthResponse, Mode, StreamError, StreamEvent
from nyaya.baseline import BaselineService
from nyaya.cache import AnswerCache
from nyaya.config import Settings, get_settings
from nyaya.cost import UnpricedModelError, total_cost_inr
from nyaya.graph.agent import AgenticService, Progress
from nyaya.llm import (
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    PromptBudgetExceeded,
    RequestDeadlineExceeded,
)
from nyaya.models import AskRequest, AskResponse, TraceEvent, UsageRecord
from nyaya.observability import configure_logging
from nyaya.retrieval.hybrid import IndexNotReadyError
from nyaya.retrieval.rerank import HybridService

logger = logging.getLogger(__name__)
SERVICE_ERRORS = (LLMError, UnpricedModelError, IndexNotReadyError, ValueError, RuntimeError)


def api_error(error: Exception) -> HTTPException:
    if isinstance(error, LLMRateLimitError):
        headers = (
            {"Retry-After": str(math.ceil(error.retry_after))}
            if (error.retry_after is not None)
            else None
        )
        return HTTPException(429, "Provider quota reached; retry later", headers=headers)
    if isinstance(error, RequestDeadlineExceeded):
        return HTTPException(504, "The request took too long; try again")
    if isinstance(error, PromptBudgetExceeded):
        return HTTPException(413, "Question and complete sources exceed the prompt budget")
    if isinstance(error, (LLMConfigurationError, UnpricedModelError)):
        return HTTPException(503, "Check the configured provider key and model prices")
    if isinstance(error, LLMError):
        return HTTPException(502, "Answer provider unavailable")
    return HTTPException(503, "Local search unavailable; check services and configuration")


def log_failure(error: Exception, mode: str, route: str, request_id: str) -> None:
    expected = isinstance(error, (LLMRateLimitError, PromptBudgetExceeded))
    # Frames only: exception messages can echo the user's question.
    frames = "".join(traceback.format_tb(error.__traceback__))[-4000:]
    logger.log(
        logging.WARNING if expected else logging.ERROR,
        "Request failed",
        extra={
            "request_metrics": {
                "request_id": request_id,
                "mode": mode,
                "route": route,
                "error_type": type(error).__name__,
                "traceback": frames,
            }
        },
    )


def create_app(
    settings: Settings | None = None,
    service: BaselineService | None = None,
    *,
    agentic_service: AgenticService | None = None,
    hybrid_service: HybridService | None = None,
) -> FastAPI:
    config = settings or get_settings()
    configure_logging(config)
    services = {
        "baseline": service or BaselineService(config),
        "hybrid": hybrid_service or HybridService(config),
        "agentic": agentic_service or AgenticService(config),
    }
    cache = AnswerCache(config)
    limiter = Limiter(
        key_func=lambda request: rate_identity(request, config),
        enabled=config.rate_limit_enabled,
        storage_uri=(
            config.rate_limit_storage_uri.get_secret_value() or config.redis_url.get_secret_value()
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            for resource in {id(value): value for value in services.values()}.values():
                await run_in_threadpool(resource.close)
            await run_in_threadpool(cache.close)

    app = FastAPI(title=config.app_name, lifespan=lifespan)
    app.state.baseline = services["baseline"]
    app.state.limiter = limiter
    app.state.cache = cache
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept"],
    )

    def process(
        question: str, mode: Mode, progress: Progress | None = None, route: str = "/ask"
    ) -> AskResponse:
        started = perf_counter()
        with llm.capture_usage() as usage:
            return process_captured(question, mode, progress, started, usage, route, uuid4().hex)

    def process_captured(
        question: str,
        mode: Mode,
        progress: Progress | None,
        started: float,
        usage: list[UsageRecord],
        route: str,
        request_id: str,
    ) -> AskResponse:
        answer = None
        try:
            if mode == "agentic":
                answer = cache.get(question)
            if answer is None:
                selected = services[mode]
                answer = (
                    selected.answer(question, progress=progress)
                    if (mode == "agentic" and progress is not None)
                    else selected.answer(question)
                )
                if mode == "agentic":
                    cache.put(question, answer)
            if usage:
                answer = answer.model_copy(
                    update={"cost_inr": total_cost_inr(usage, config.model_prices_inr)}
                )
            return answer.model_copy(update={"latency_ms": (perf_counter() - started) * 1000})
        except Exception as error:
            log_failure(error, mode, route, request_id)
            raise
        finally:
            logger.info(
                "Request completed",
                extra={
                    "request_metrics": {
                        "request_id": request_id,
                        "mode": mode,
                        "route": answer.route if answer else "error",
                        "rewrites": answer.rewrites if answer else 0,
                        "n_docs": len(answer.sources) if answer else 0,
                        "grounded": answer.grounded if answer else False,
                        "latency_ms": (perf_counter() - started) * 1000,
                        "cost_inr": str(answer.cost_inr) if answer else None,
                        "cached": answer.cached if answer else False,
                    }
                },
            )

    def validate_mode(payload: AskRequest, mode: Mode) -> None:
        expected = 5 if mode == "baseline" else config.top_k_rerank
        if payload.top_k not in (None, expected):
            raise HTTPException(422, f"{mode} retrieval uses a fixed top_k of {expected}")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(mode=config.default_mode)

    mode_parameter = Query(default=config.default_mode)

    @app.post("/ask", response_model=AskResponse)
    @limiter.shared_limit(config.rate_limit, scope="ask")
    async def ask(
        request: Request,
        payload: AskRequest,
        mode: Mode = mode_parameter,
    ) -> AskResponse:
        validate_mode(payload, mode)
        try:
            return await asyncio.wait_for(
                run_in_threadpool(process, payload.question, mode), config.request_timeout_seconds
            )
        except TimeoutError:
            expired = RequestDeadlineExceeded("Request deadline passed")
            log_failure(expired, mode, "/ask", uuid4().hex)
            raise api_error(expired) from None
        except SERVICE_ERRORS as error:
            raise api_error(error) from None

    @app.post("/ask/stream")
    @limiter.shared_limit(config.rate_limit, scope="ask")
    async def stream(
        request: Request,
        payload: AskRequest,
        mode: Mode = mode_parameter,
    ) -> StreamingResponse:
        validate_mode(payload, mode)

        async def events() -> AsyncIterator[str]:
            queue: asyncio.Queue[TraceEvent] = asyncio.Queue()
            loop = asyncio.get_running_loop()
            cancelled = Event()
            deadline = loop.time() + config.request_timeout_seconds

            def progress(event: TraceEvent) -> None:
                if cancelled.is_set():
                    raise RuntimeError("Request disconnected")
                loop.call_soon_threadsafe(queue.put_nowait, event)

            task = asyncio.create_task(
                run_in_threadpool(process, payload.question, mode, progress, "/ask/stream")
            )
            try:
                yield StreamEvent(event="start").encode()
                while not task.done() or not queue.empty():
                    if await request.is_disconnected():
                        return
                    if loop.time() > deadline:
                        expired = RequestDeadlineExceeded("Request deadline passed")
                        log_failure(expired, mode, "/ask/stream", uuid4().hex)
                        raise expired
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.25)
                        yield StreamEvent(event="progress", progress=event).encode()
                    except TimeoutError:
                        continue
                response = await task
                # Send only text that has passed the pipeline's validation.
                for token in re.findall(r"\S+\s*", response.answer):
                    yield StreamEvent(event="token", text=token).encode()
                yield StreamEvent(event="final", response=response).encode()
            except SERVICE_ERRORS as error:
                failure = api_error(error)
                yield StreamEvent(
                    event="error",
                    error=StreamError(
                        status_code=failure.status_code,
                        detail=str(failure.detail),
                        retry_after=(failure.headers or {}).get("Retry-After"),
                    ),
                ).encode()
            finally:
                cancelled.set()
                if not task.done():
                    task.add_done_callback(
                        lambda future: future.exception() if not future.cancelled() else None
                    )

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.exception_handler(RedisError)
    async def rate_storage_unavailable(request: Request, error: RedisError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Request limiter unavailable"})

    return app


app = create_app()
