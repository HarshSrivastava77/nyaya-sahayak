import json
import logging
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar, cast

import tiktoken
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception, stop_after_attempt

from nyaya.config import Settings, get_settings
from nyaya.models import TokenUsage, UsageRecord

logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)
_usage_records: ContextVar[list[UsageRecord] | None] = ContextVar("usage_records", default=None)
_call_reservation: ContextVar[Callable[[], None] | None] = ContextVar(
    "call_reservation",
    default=None,
)


@contextmanager
def limit_calls(reserve: Callable[[], None]) -> Iterator[None]:
    token = _call_reservation.set(reserve)
    try:
        yield
    finally:
        _call_reservation.reset(token)


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


class PromptBudgetExceeded(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    def __init__(self, retry_after: float | None) -> None:
        super().__init__("Provider rate limit reached; wait for the quota reset before retrying")
        self.retry_after = retry_after


@contextmanager
def capture_usage() -> Iterator[list[UsageRecord]]:
    parent = _usage_records.get()
    records: list[UsageRecord] = []
    token = _usage_records.set(records)
    try:
        yield records
    finally:
        _usage_records.reset(token)
        if parent is not None:
            parent.extend(records)


def _retry_after(error: BaseException) -> float | None:
    if not isinstance(error, APIStatusError):
        return None
    value = error.response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, seconds) if math.isfinite(seconds) else None


def _retryable(error: BaseException, settings: Settings) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    if isinstance(error, RateLimitError):
        if error.code in {"insufficient_quota", "daily_limit_exceeded"}:
            return False
        delay = _retry_after(error)
        return delay is None or delay <= settings.llm_max_retry_wait_seconds
    if isinstance(error, APIStatusError) and error.status_code >= 500:
        delay = _retry_after(error)
        return delay is None or delay <= settings.llm_max_retry_wait_seconds
    return False


def _wait_seconds(error: BaseException, attempt: int) -> float:
    requested = _retry_after(error)
    return requested if requested is not None else min(2 ** (attempt - 1), 4)


def estimate_prompt_tokens(
    messages: Sequence[ChatCompletionMessageParam],
    response_format: dict[str, Any] | None = None,
) -> int:
    serialized = json.dumps(
        {"messages": list(messages), "response_format": response_format}, ensure_ascii=False
    )
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(serialized, disallowed_special=())) + 32 * len(messages)


def chat(
    messages: Sequence[ChatCompletionMessageParam],
    model: str | None = None,
    temperature: float = 0,
    response_format: dict[str, Any] | None = None,
    *,
    settings: Settings | None = None,
) -> tuple[str, TokenUsage]:
    config = settings if settings is not None else get_settings()
    selected = model or config.llm_model
    is_groq = selected.startswith("groq/")
    provider_model = selected.removeprefix("groq/") if is_groq else selected
    key = config.groq_api_key if is_groq else config.openai_api_key
    if not key.get_secret_value().strip():
        variable = "GROQ_API_KEY" if is_groq else "OPENAI_API_KEY"
        raise LLMConfigurationError(f"Set {variable} in the local configuration")
    if not messages or not provider_model:
        raise LLMConfigurationError("Provide messages and a nonempty model name")

    # This tokenizer estimate is a local guard, not the provider's quota counter.
    estimated_tokens = estimate_prompt_tokens(messages, response_format)
    if estimated_tokens > config.llm_prompt_token_budget:
        raise PromptBudgetExceeded(
            "Prompt exceeds LLM_PROMPT_TOKEN_BUDGET; reduce context or history"
        )

    kwargs: dict[str, Any] = {
        "model": provider_model,
        "messages": list(messages),
        "temperature": temperature,
        "max_completion_tokens": config.llm_max_output_tokens,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    if is_groq and provider_model.startswith("openai/gpt-oss-"):
        kwargs["reasoning_effort"] = "low"

    reserve = _call_reservation.get()
    if reserve is not None:
        reserve()
    fallback_key = config.groq_fallback_api_key.get_secret_value().strip() if is_groq else ""
    if fallback_key == key.get_secret_value().strip():
        fallback_key = ""
    fallback_pending = False
    try:
        with ExitStack() as clients:
            client = clients.enter_context(
                OpenAI(
                    api_key=key.get_secret_value(),
                    base_url=(
                        "https://api.groq.com/openai/v1" if is_groq else "https://api.openai.com/v1"
                    ),
                    timeout=config.llm_timeout_seconds,
                    max_retries=0,
                )
            )
            attempts = Retrying(
                stop=stop_after_attempt(config.llm_max_attempts),
                retry=retry_if_exception(
                    lambda error: fallback_pending or _retryable(error, config)
                ),
                wait=lambda state: (
                    0
                    if fallback_pending
                    else min(
                        config.llm_max_retry_wait_seconds,
                        _wait_seconds(
                            cast(BaseException, state.outcome.exception()), state.attempt_number
                        ),
                    )
                ),
                reraise=True,
            )
            for attempt in attempts:
                with attempt:
                    if fallback_pending:
                        client = clients.enter_context(
                            OpenAI(
                                api_key=fallback_key,
                                base_url="https://api.groq.com/openai/v1",
                                timeout=config.llm_timeout_seconds,
                                max_retries=0,
                            )
                        )
                        fallback_key = ""
                        fallback_pending = False
                        logger.warning("Groq quota reached; using fallback credential")
                    try:
                        completion = client.chat.completions.create(**kwargs)
                    except RateLimitError:
                        fallback_pending = bool(fallback_key) and (
                            attempt.retry_state.attempt_number < config.llm_max_attempts
                        )
                        raise
    except RateLimitError as error:
        raise LLMRateLimitError(_retry_after(error)) from None
    except APIConnectionError:
        raise LLMError("Provider connection failed after bounded retries") from None
    except APIStatusError as error:
        if error.status_code == 400 and error.code == "output_parse_failed":
            raise LLMResponseError("Provider structured output could not be parsed") from None
        raise LLMError(f"Provider request failed with HTTP {error.status_code}") from None

    if completion.usage is None:
        raise LLMResponseError("Provider returned no token usage; cost cannot be calculated")
    usage = TokenUsage(
        prompt_tokens=completion.usage.prompt_tokens,
        completion_tokens=completion.usage.completion_tokens,
    )
    records = _usage_records.get()
    if records is not None:
        records.append(UsageRecord(model=selected, usage=usage))
    logger.info(
        "LLM completion",
        extra={
            "model": selected,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
        },
    )
    if not completion.choices:
        raise LLMResponseError("Provider returned no answer choices")
    choice = completion.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise LLMResponseError("Provider returned an incomplete, empty or refused answer")
    return choice.message.content, usage


def chat_json(
    messages: Sequence[ChatCompletionMessageParam],
    schema: type[SchemaT],
    *,
    model: str | None = None,
    settings: Settings | None = None,
) -> SchemaT:
    formatted: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": False,
            "schema": schema.model_json_schema(),
        },
    }
    text, _ = chat(messages, model=model, response_format=formatted, settings=settings)
    try:
        return schema.model_validate_json(text)
    except ValidationError:
        raise LLMResponseError("Provider JSON failed schema validation") from None
