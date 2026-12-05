from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from nyaya.config import Settings
from nyaya.models import AskRequest, Chunk


def test_settings_load_dotenv_and_mask_key(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "GROQ_API_KEY=local-test-value\nGROQ_FALLBACK_API_KEY=fallback-test-value\nTOP_K_RERANK=2\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env)
    assert settings.groq_api_key == SecretStr("local-test-value")
    assert "local-test-value" not in repr(settings)
    assert settings.groq_fallback_api_key == SecretStr("fallback-test-value")
    assert "fallback-test-value" not in repr(settings)
    assert settings.top_k_rerank == 2


@pytest.mark.parametrize(
    "values", [{"llm_max_attempts": 0}, {"top_k_retrieve": 2, "top_k_rerank": 3}]
)
def test_settings_reject_invalid_limits(values: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_model_price_configuration_loads_from_dotenv(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        'MODEL_PRICES_INR={"custom":{"input_inr_per_million":12,"output_inr_per_million":24}}\n',
        encoding="utf-8",
    )
    settings = Settings(_env_file=env)
    assert settings.model_prices_inr["custom"].output_inr_per_million == 24


@pytest.mark.parametrize("question", ["", " \n\t "])
def test_blank_questions_are_rejected(question: str) -> None:
    with pytest.raises(ValidationError):
        AskRequest(question=question)


def test_question_is_trimmed() -> None:
    assert AskRequest(question="  What is cheating?  ").question == "What is cheating?"


@pytest.mark.parametrize("override", [{"page_start": 0}, {"source_url": "not-a-url"}])
def test_chunk_rejects_unusable_source_metadata(override: dict[str, object]) -> None:
    values = {
        "id": "test-section",
        "act": "Example Act",
        "year": 2023,
        "chapter": "IV",
        "section_no": "1",
        "section_title": "Example",
        "text": "Fixture source text",
        "source_url": "https://example.com/source.pdf",
        "page_start": 1,
    }
    with pytest.raises(ValidationError):
        Chunk(**(values | override))
