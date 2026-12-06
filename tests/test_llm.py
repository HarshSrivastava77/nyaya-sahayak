from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from pydantic import BaseModel

from nyaya import llm
from nyaya.config import Settings


@pytest.fixture
def config() -> Settings:
    return Settings(
        _env_file=None, groq_api_key="local-test-value", openai_api_key="other-test-value"
    )


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    factory = MagicMock()
    client = factory.return_value.__enter__.return_value
    client.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Hello"))],
    )
    monkeypatch.setattr(llm, "OpenAI", factory)
    encoder = MagicMock()
    encoder.encode.side_effect = lambda text, **kwargs: list(range(len(text) // 4))
    monkeypatch.setattr(llm.tiktoken, "get_encoding", lambda name: encoder)
    yield factory


def provider_error(
    kind: type[APIStatusError],
    status: int,
    retry_after: str | None = None,
    code: str | None = None,
) -> APIStatusError:
    response = MagicMock()
    response.status_code = status
    response.headers = {"retry-after": retry_after} if retry_after is not None else {}
    return kind("Fixture provider error", response=response, body={"code": code})


def test_groq_routes_to_correct_endpoint_with_one_sdk_attempt(
    sdk: MagicMock, config: Settings
) -> None:
    text, usage = llm.chat([{"role": "user", "content": "Say hi"}], settings=config)
    assert text == "Hello"
    assert usage.total_tokens == 25
    assert sdk.call_args.kwargs["base_url"] == "https://api.groq.com/openai/v1"
    assert sdk.call_args.kwargs["api_key"] == "local-test-value"
    assert sdk.call_args.kwargs["max_retries"] == 0
    kwargs = sdk.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-20b"
    assert kwargs["max_completion_tokens"] == 1024
    assert kwargs["reasoning_effort"] == "low"


def test_non_groq_model_uses_other_provider_key(sdk: MagicMock, config: Settings) -> None:
    llm.chat([{"role": "user", "content": "Hi"}], model="fixture-model", settings=config)
    assert sdk.call_args.kwargs["base_url"] == "https://api.openai.com/v1"
    assert sdk.call_args.kwargs["api_key"] == "other-test-value"


def test_groq_fallback_is_bounded_and_keeps_credentials_separate(
    sdk: MagicMock,
    config: Settings,
) -> None:
    config.groq_fallback_api_key = type(config.groq_api_key)("fallback-fixture")
    client = sdk.return_value.__enter__.return_value
    completion = client.chat.completions.create.return_value
    client.chat.completions.create.side_effect = [provider_error(RateLimitError, 429), completion]
    assert llm.chat([{"role": "user", "content": "Hello"}], settings=config)[0] == "Hello"
    assert client.chat.completions.create.call_count == 2
    assert sdk.call_args_list[1].kwargs["api_key"] == "fallback-fixture"


def test_auth_failure_does_not_switch_to_fallback(sdk: MagicMock, config: Settings) -> None:
    config.groq_fallback_api_key = type(config.groq_api_key)("fallback-fixture")
    client = sdk.return_value.__enter__.return_value
    client.chat.completions.create.side_effect = provider_error(AuthenticationError, 401)
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "Hello"}], settings=config)
    assert sdk.call_count == 1


def test_missing_key_and_large_prompt_make_no_sdk_call(sdk: MagicMock, config: Settings) -> None:
    empty = Settings(_env_file=None, groq_api_key="")
    with pytest.raises(llm.LLMConfigurationError):
        llm.chat([{"role": "user", "content": "Hi"}], settings=empty)
    with pytest.raises(llm.PromptBudgetExceeded):
        llm.chat([{"role": "user", "content": "x" * 20_000}], settings=config)
    sdk.assert_not_called()


def test_structured_schema_budget_is_counted(sdk: MagicMock, config: Settings) -> None:
    with pytest.raises(llm.PromptBudgetExceeded):
        llm.chat(
            [{"role": "user", "content": "Hi"}],
            response_format={"type": "json_schema", "description": "x" * 20_000},
            settings=config,
        )
    sdk.assert_not_called()


def test_auth_failure_is_not_retried_or_exposed(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = provider_error(AuthenticationError, 401)
    with pytest.raises(llm.LLMError, match="HTTP 401"):
        llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert create.call_count == 1


def test_short_rate_limit_retries_once(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = [provider_error(RateLimitError, 429, "0"), create.return_value]
    llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert create.call_count == 2


@pytest.mark.parametrize("code,delay", [(None, "120"), ("daily_limit_exceeded", "0")])
def test_long_wait_or_daily_quota_stops_without_retry(
    sdk: MagicMock, config: Settings, code: str | None, delay: str
) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = provider_error(RateLimitError, 429, delay, code)
    with pytest.raises(llm.LLMRateLimitError) as caught:
        llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert caught.value.retry_after == float(delay)
    assert create.call_count == 1


def test_repeated_rate_limit_has_bounded_attempts(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = provider_error(RateLimitError, 429, "0")
    with pytest.raises(llm.LLMRateLimitError):
        llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert create.call_count == config.llm_max_attempts


def test_transient_server_failure_retries_once(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = [provider_error(APIStatusError, 503, "0"), create.return_value]
    llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert create.call_count == 2


def test_connection_failure_has_bounded_attempts(sdk: MagicMock, config: Settings) -> None:
    config.llm_max_retry_wait_seconds = 0
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = APIConnectionError(request=MagicMock())
    with pytest.raises(llm.LLMError, match="connection failed"):
        llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert create.call_count == config.llm_max_attempts


class Decision(BaseModel):
    relevant: bool


def test_structured_output_validation_records_usage(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.return_value.choices[0].message.content = '{"relevant":true}'
    with llm.capture_usage() as records:
        result = llm.chat_json([{"role": "user", "content": "Classify"}], Decision, settings=config)
    assert result.relevant is True
    assert records[0].model == config.llm_model
    assert records[0].usage.completion_tokens == 5
    assert create.call_args.kwargs["response_format"]["type"] == "json_schema"


def test_malformed_json_is_rejected_and_still_accounted(sdk: MagicMock, config: Settings) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.return_value.choices[0].message.content = '{"wrong_field":1}'
    with llm.capture_usage() as records, pytest.raises(llm.LLMResponseError):
        llm.chat_json([{"role": "user", "content": "Classify"}], Decision, settings=config)
    assert len(records) == 1
    assert create.call_count == 1


def test_truncated_response_is_rejected_and_still_accounted(
    sdk: MagicMock, config: Settings
) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.return_value.choices[0].finish_reason = "length"
    with llm.capture_usage() as records, pytest.raises(llm.LLMResponseError):
        llm.chat([{"role": "user", "content": "Hi"}], settings=config)
    assert len(records) == 1


def test_structured_provider_parse_failure_is_response_error(
    sdk: MagicMock, config: Settings
) -> None:
    create = sdk.return_value.__enter__.return_value.chat.completions.create
    create.side_effect = provider_error(APIStatusError, 400, code="output_parse_failed")
    with pytest.raises(llm.LLMResponseError, match="structured output"):
        llm.chat([{"role": "user", "content": "Classify"}], settings=config)
