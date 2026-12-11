from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from nyaya import llm
from nyaya.baseline import BaselineService, baseline_answer, pack_context, validate_answer
from nyaya.config import Settings
from nyaya.cost import UnpricedModelError
from nyaya.graph.prompts import NOT_FOUND, generation_messages
from nyaya.models import Chunk, ModelPrice, TokenUsage


def test_baseline_retrieves_five_and_records_actual_usage_cost(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_settings.model_prices_inr = {
        baseline_settings.llm_model: ModelPrice(input_inr_per_million=3, output_inr_per_million=5),
    }
    retrieve = MagicMock(return_value=sample_sources)
    chat = MagicMock(
        return_value=(
            "An answer [Bharatiya Nyaya Sanhita, Section 318]",
            TokenUsage(prompt_tokens=1000, completion_tokens=100),
        )
    )
    monkeypatch.setattr(llm, "chat", chat)
    response = baseline_answer(
        "  A question? ", service=BaselineService(baseline_settings, retrieve)
    )
    retrieve.assert_called_once_with("A question?", 5)
    chat.assert_called_once()
    assert response.route == "baseline"
    assert response.cost_inr == Decimal("0.0035")
    assert response.latency_ms >= 0
    assert response.citations[0].section_no == "318"
    assert response.sources == sample_sources


def test_context_packing_uses_the_same_budget_as_the_llm_wrapper(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    question = "A question?"
    limit = llm.estimate_prompt_tokens(generation_messages(question, sample_sources[:1]))
    baseline_settings.llm_prompt_token_budget = limit
    selected = pack_context(question, sample_sources, baseline_settings)
    assert selected == sample_sources[:1]
    assert llm.estimate_prompt_tokens(generation_messages(question, selected)) <= limit


def test_unfittable_sources_fail_before_calling_the_provider(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_settings.llm_prompt_token_budget = 128
    chat = MagicMock()
    monkeypatch.setattr(llm, "chat", chat)
    with pytest.raises(llm.PromptBudgetExceeded):
        BaselineService(baseline_settings, lambda q, k: sample_sources).answer("A question?")
    chat.assert_not_called()


def test_empty_retrieval_returns_exact_refusal_without_a_provider_call(
    baseline_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = MagicMock()
    monkeypatch.setattr(llm, "chat", chat)
    response = BaselineService(baseline_settings, lambda q, k: []).answer("A question?")
    assert response.answer == NOT_FOUND
    assert response.cost_inr == 0
    assert response.sources == []
    chat.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    [
        "An answer without citations",
        "An answer [Bharatiya Nyaya Sanhita, Section 999]",
        "An answer [Consumer Protection Act, Section 318]",
        "An answer [BNS, Section 318]",
        "An answer [Bharatiya Nyaya Sanhita, Section 318] [Fake Act, Section abc]",
        "An answer 【Bharatiya Nyaya Sanhita, Section 999】",
        "An answer 【Consumer Protection Act, Section 318】",
        "An answer 【BNS, Section 318】",
        "An answer [Bharatiya Nyaya Sanhita, Section 318] 【Fake Act, Section abc】",
        "An answer 【Bharatiya Nyaya Sanhita, Section 318",
    ],
)
def test_missing_invented_or_malformed_citations_fail_closed(
    sample_sources: list[Chunk],
    answer: str,
) -> None:
    text, citations, fixed = validate_answer(answer, sample_sources)
    assert text == NOT_FOUND
    assert citations == []
    assert fixed is True


def test_citation_normalization_deduplicates_and_preserves_source_names(
    sample_sources: list[Chunk],
) -> None:
    answer = "First [bharatiya nyaya sanhita, section 318]. Second "
    answer += "[Bharatiya Nyaya Sanhita, Section 318]."
    text, citations, fixed = validate_answer(answer, sample_sources)
    assert text.count("[Bharatiya Nyaya Sanhita, Section 318]") == 2
    assert len(citations) == 1
    assert fixed is True


def test_prose_source_citations_are_canonicalized(
    sample_sources: list[Chunk],
) -> None:
    answer = (
        "A product liability action is available under Consumer Protection Act, "
        "Chapter VI, Section 83."
    )
    source = sample_sources[0].model_copy(
        update={"act": "Consumer Protection Act", "section_no": "83"}
    )
    normalized, citations, fixed = validate_answer(answer, [source])
    assert normalized.endswith("[Consumer Protection Act, Section 83].")
    assert citations[0].section_no == "83"
    assert fixed is True


@pytest.mark.parametrize(
    "text",
    [
        "An answer 【Bharatiya Nyaya Sanhita, Section 318】.",
        "An answer [Bharatiya Nyaya Sanhita, Section 318] "
        "and 【Bharatiya Nyaya Sanhita, Section 318】.",
    ],
)
def test_unicode_citation_brackets_are_canonicalized(
    sample_sources: list[Chunk],
    text: str,
) -> None:
    normalized, citations, fixed = validate_answer(text, sample_sources)
    assert normalized != NOT_FOUND
    assert "【" not in normalized and "】" not in normalized
    assert "[Bharatiya Nyaya Sanhita, Section 318]" in normalized
    assert len(citations) == 1
    assert fixed is True


def test_consumer_repeal_answer_with_unicode_citation_is_not_refused(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = sample_sources[0].model_copy(
        update={"act": "Consumer Protection Act", "section_no": "107"}
    )
    raw = (
        "The 2019 Act repeals the earlier Consumer Protection Act, 1986"
        "【Consumer Protection Act, Section 107】."
    )
    monkeypatch.setattr(
        llm,
        "chat",
        MagicMock(return_value=(raw, TokenUsage(prompt_tokens=100, completion_tokens=20))),
    )
    response = BaselineService(baseline_settings, lambda q, k: [source]).answer(
        "Which earlier Consumer Protection Act does the 2019 Act repeal?"
    )
    assert response.answer.endswith("[Consumer Protection Act, Section 107].")
    assert response.citations[0].section_no == "107"
    assert response.citation_fixed is True


def test_model_refusal_is_exact_and_still_accounts_for_usage(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = MagicMock(return_value=(NOT_FOUND, TokenUsage(prompt_tokens=100, completion_tokens=20)))
    monkeypatch.setattr(llm, "chat", chat)
    response = BaselineService(baseline_settings, lambda q, k: sample_sources).answer("A question?")
    assert response.answer == NOT_FOUND
    assert response.citations == []
    assert response.citation_fixed is False
    assert response.sources == sample_sources


def test_unpriced_model_is_detected_before_a_provider_call(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_settings.llm_model = "unpriced-model"
    chat = MagicMock()
    monkeypatch.setattr(llm, "chat", chat)
    with pytest.raises(UnpricedModelError):
        BaselineService(baseline_settings, lambda q, k: sample_sources).answer("A question?")
    chat.assert_not_called()


@pytest.mark.parametrize("subsection", ["(4)", "(1)(a)"])
def test_subsection_citations_resolve_to_the_retrieved_section(
    sample_sources: list[Chunk], subsection: str
) -> None:
    answer = f"Cheating is punishable [Bharatiya Nyaya Sanhita, Section 318{subsection}]."
    text, citations, fixed = validate_answer(answer, sample_sources)
    assert text == "Cheating is punishable [Bharatiya Nyaya Sanhita, Section 318]."
    assert [(c.act, c.section_no) for c in citations] == [("Bharatiya Nyaya Sanhita", "318")]
    assert fixed is True


def test_subsection_of_an_unretrieved_section_is_rejected(sample_sources: list[Chunk]) -> None:
    text, citations, _ = validate_answer(
        "Claim [Bharatiya Nyaya Sanhita, Section 999(2)].", sample_sources
    )
    assert text == NOT_FOUND
    assert citations == []
