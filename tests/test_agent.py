from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nyaya.config import Settings
from nyaya.graph.agent import (
    AgenticService,
    GroundingGrade,
    RelevanceGrade,
    RouteDecision,
    clean_citations,
    deterministic_mapping_answer,
    fallback_route,
)
from nyaya.graph.mapping import normalize_legal_query, rewrite_query
from nyaya.graph.prompts import BUDGET_EXHAUSTED, NOT_FOUND
from nyaya.models import Chunk, TokenUsage


def test_agent_packing_includes_mapping_and_regeneration_feedback(
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    from nyaya import llm
    from nyaya.graph.agent import GraphState, pack_agent_context
    from nyaya.graph.prompts import agent_generation_messages

    state = GraphState(
        question="IPC 420",
        mapping_notes=["IPC 420 corresponds to BNS 318(4)"],
        feedback=["Retain the relevant subsection conditions."],
    )
    limit = llm.estimate_prompt_tokens(
        agent_generation_messages(
            state.question, sample_sources[:1], state.mapping_notes, state.feedback
        )
    )
    settings = baseline_settings.model_copy(update={"llm_prompt_token_budget": limit})
    chosen = pack_agent_context(state, sample_sources, settings)
    assert chosen == sample_sources[:1]
    assert (
        llm.estimate_prompt_tokens(
            agent_generation_messages(state.question, chosen, state.mapping_notes, state.feedback)
        )
        <= limit
    )


def test_mapping_supports_both_orders_and_one_to_many() -> None:
    path = Path("data/ipc_bns_mapping.csv")
    for question in ("IPC 420", "section 420 IPC", "section 420 of the IPC"):
        query, notes = rewrite_query(question, path)
        assert "318" in query
        assert notes
    assert rewrite_query("IPC 9999", path)[1] == []


def test_mapping_resolves_ipc_offence_name_without_a_section_number() -> None:
    query, notes = rewrite_query(
        "Tell me the IPC section for murder", Path("data/ipc_bns_mapping.csv")
    )
    assert any("IPC 302 maps to Bharatiya Nyaya Sanhita Section 103" in note for note in notes)
    assert "Punishment for murder" in query


def test_mapping_prefers_attempt_to_murder_over_murder() -> None:
    query, notes = rewrite_query(
        "Which IPC section covers attempt to murder", Path("data/ipc_bns_mapping.csv")
    )
    assert any("IPC 307 maps to Bharatiya Nyaya Sanhita Section 109" in note for note in notes)
    assert "Attempt to murder" in query


def test_mapping_understands_plain_language_offence_phrasing() -> None:
    query, notes = rewrite_query(
        "What IPC section applies when someone tries to kill another person",
        Path("data/ipc_bns_mapping.csv"),
    )
    assert any("IPC 307 maps to Bharatiya Nyaya Sanhita Section 109" in note for note in notes)
    assert "Attempt to murder" in query


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("someone tries to kill another person", "attempt to murder"),
        ("someone stole my phone", "snatching"),
        ("he keeps following me everywhere", "stalking"),
        ("my product is defective", "product liability"),
        ("how long to file consumer complaint", "limitation period"),
        ("What punishmant applies to a fake document?", "forgery"),
    ],
)
def test_normalizer_understands_informal_and_misspelled_intent(question: str, intent: str) -> None:
    assert intent in normalize_legal_query(question)


def test_fallback_route_recognizes_indirect_section_lookup() -> None:
    assert fallback_route("What does provision 103 in BNS say?").route == "section_lookup"


def test_ipc_mapping_answer_is_deterministic_and_grounded(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    source = sample_sources[0].model_copy(
        update={"section_no": "109", "section_title": "Attempt to murder"}
    )
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="section_lookup"),
                RelevanceGrade(relevant_ids=[source.id]),
            ]
        ),
    )
    generation = MagicMock()
    monkeypatch.setattr("nyaya.llm.chat", generation)
    result = AgenticService(baseline_settings, lambda _query, _k: [source]).answer(
        "Which BNS section corresponds to IPC 307?"
    )
    assert result.grounded
    assert "IPC 307 corresponds to Bharatiya Nyaya Sanhita Section 109" in result.answer
    assert result.citations[0].section_no == "109"
    generation.assert_not_called()


def test_fallback_route_handles_structured_output_failure() -> None:
    consumer = fallback_route(
        "What direction can the Central Authority issue about a false advertisement?"
    )
    assert consumer.route == "legal_question"
    assert consumer.act == "Consumer Protection Act"
    assert fallback_route("What is the weather?").route == "out_of_scope"
    assert fallback_route("IPC 420").route == "section_lookup"


def test_out_of_scope_ends_without_retrieval_or_generation(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            return_value=RouteDecision(route="out_of_scope"),
        ),
    )
    generate = MagicMock()
    monkeypatch.setattr("nyaya.llm.chat", generate)
    retrieve = MagicMock()
    result = AgenticService(baseline_settings, retrieve).answer("Weather?")
    assert result.answer == NOT_FOUND
    assert result.answer == "Out of scope / not found in the available laws and circulars."
    assert "lawyer" not in result.answer.casefold()
    assert [event.node for event in result.trace] == ["route", "refuse"]
    retrieve.assert_not_called()
    generate.assert_not_called()


def test_success_returns_only_grounded_citations_and_progress(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="section_lookup"),
                RelevanceGrade(relevant_ids=[sample_sources[0].id]),
                GroundingGrade(grounded=True),
            ]
        ),
    )
    monkeypatch.setattr(
        "nyaya.llm.chat",
        MagicMock(
            return_value=(
                "Fixture fact [Bharatiya Nyaya Sanhita, Section 318] [Invented Act, Section 9]",
                TokenUsage(prompt_tokens=20, completion_tokens=10),
            )
        ),
    )
    progress = MagicMock()
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    result = AgenticService(settings, lambda q, k: sample_sources).answer(
        "What does the supplied section say?", progress
    )
    assert result.grounded and result.citation_fixed
    assert len(result.citations) == 1
    assert "Invented Act" not in result.answer
    assert not result.mapping_notes
    assert progress.call_count == len(result.trace)


def test_rewrite_and_regeneration_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    structured = MagicMock(return_value=RouteDecision(route="legal_question"))
    monkeypatch.setattr("nyaya.llm.chat_json", structured)
    retrieve = MagicMock(return_value=[])
    result = AgenticService(settings, retrieve).answer("A legal question")
    assert retrieve.call_count == 3
    assert result.answer == NOT_FOUND
    structured.side_effect = [
        RouteDecision(route="legal_question"),
        RelevanceGrade(relevant_ids=[sample_sources[0].id]),
        GroundingGrade(grounded=False, unsupported_claims=["Unsupported"]),
        GroundingGrade(grounded=False, unsupported_claims=["Still unsupported"]),
    ]
    generation = MagicMock(
        return_value=(
            "Claim [Bharatiya Nyaya Sanhita, Section 318]",
            TokenUsage(prompt_tokens=1, completion_tokens=1),
        )
    )
    monkeypatch.setattr("nyaya.llm.chat", generation)
    result = AgenticService(settings, lambda q, k: sample_sources).answer("A legal question")
    assert generation.call_count == 2
    assert result.answer == NOT_FOUND
    assert not result.citations


def test_request_budget_refuses_without_unbounded_calls(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    structured = MagicMock(return_value=RouteDecision(route="legal_question"))
    monkeypatch.setattr("nyaya.llm.chat_json", structured)
    settings = baseline_settings.model_copy(update={"graph_max_calls": 1})
    result = AgenticService(settings, lambda q, k: sample_sources).answer("A legal question")
    assert result.answer == BUDGET_EXHAUSTED
    assert result.answer != NOT_FOUND
    assert result.route == "budget_exhausted"
    assert not result.grounded and not result.citations and not result.sources
    assert structured.call_count == 1
    assert result.trace[-1].node == "budget_exhausted"


def test_model_draft_starting_with_ipc_is_still_grounded_by_the_checker(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    source = sample_sources[1]
    structured = MagicMock(
        side_effect=[
            RouteDecision(route="section_lookup"),
            RelevanceGrade(relevant_ids=[source.id]),
            GroundingGrade(grounded=False, unsupported_claims=["Invented fine"]),
            GroundingGrade(grounded=False, unsupported_claims=["Invented fine"]),
        ]
    )
    monkeypatch.setattr("nyaya.llm.chat_json", structured)
    monkeypatch.setattr(
        "nyaya.llm.chat",
        MagicMock(
            return_value=(
                f"IPC 420 carries an invented fine [Bharatiya Nyaya Sanhita, Section "
                f"{source.section_no}]",
                TokenUsage(prompt_tokens=1, completion_tokens=1),
            )
        ),
    )
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    result = AgenticService(settings, lambda _query, _k: [source]).answer("What does IPC 420 say?")
    assert result.mapping_notes
    assert not result.grounded
    assert result.answer == NOT_FOUND
    assert structured.call_count == 4


def test_clean_citations_drops_unsupported_subsection_citations_but_keeps_the_answer(
    sample_sources: list[Chunk],
) -> None:
    text, citations, fixed = clean_citations(
        "Fact [Bharatiya Nyaya Sanhita, Section 318(4)] [Invented Act, Section 9(1)]",
        sample_sources,
    )
    assert text.startswith("Fact [Bharatiya Nyaya Sanhita, Section 318]")
    assert "Invented Act" not in text
    assert [c.section_no for c in citations] == ["318"]
    assert fixed is True


def test_zero_rewrites_still_applies_ipc_mapping_before_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json", MagicMock(return_value=RouteDecision(route="section_lookup"))
    )
    retrieve = MagicMock(return_value=[])
    settings = baseline_settings.model_copy(update={"max_rewrites": 0})
    result = AgenticService(settings, retrieve).answer("IPC 420")
    assert result.mapping_notes
    assert "318" in retrieve.call_args.args[0]
    assert retrieve.call_count == 1
    assert result.answer == NOT_FOUND


def test_model_not_found_reply_is_final_and_not_regenerated(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="legal_question"),
                RelevanceGrade(relevant_ids=[sample_sources[0].id]),
            ]
        ),
    )
    usage = TokenUsage(prompt_tokens=1, completion_tokens=1)
    generation = MagicMock(return_value=(NOT_FOUND, usage))
    monkeypatch.setattr("nyaya.llm.chat", generation)
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    result = AgenticService(settings, lambda _query, _k: sample_sources).answer("A legal question")
    assert generation.call_count == 1
    assert result.answer == NOT_FOUND
    assert [event.node for event in result.trace][-3:] == ["generate", "ground", "refuse"]


def test_uncited_draft_is_still_regenerated_with_feedback(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="legal_question"),
                RelevanceGrade(relevant_ids=[sample_sources[0].id]),
                GroundingGrade(grounded=True),
            ]
        ),
    )
    usage = TokenUsage(prompt_tokens=1, completion_tokens=1)
    generation = MagicMock(
        side_effect=[
            ("A claim with no citation", usage),
            ("A claim [Bharatiya Nyaya Sanhita, Section 318]", usage),
        ]
    )
    monkeypatch.setattr("nyaya.llm.chat", generation)
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    result = AgenticService(settings, lambda _query, _k: sample_sources).answer("A legal question")
    assert generation.call_count == 2
    assert result.grounded


_NOTE = "IPC 302 maps to Bharatiya Nyaya Sanhita Section 103: Punishment for murder"


@pytest.mark.parametrize(
    "question",
    [
        "Which BNS section corresponds to IPC 302?",
        "What BNS section corresponds to section 302 IPC?",
        "Where does IPC 302 appear in the IPC-to-BNS correspondence table?",
        "IPC 302",
        "What is IPC 302?",
    ],
)
def test_pure_mapping_questions_get_the_deterministic_answer(
    question: str, sample_sources: list[Chunk]
) -> None:
    source = sample_sources[0].model_copy(update={"section_no": "103"})
    answer = deterministic_mapping_answer(question, [_NOTE], [source])
    assert answer is not None
    assert "IPC 302 corresponds to" in answer


@pytest.mark.parametrize(
    "question",
    [
        "What is the punishment under IPC 302?",
        "Explain IPC 302",
        "Which BNS section corresponds to IPC 302 and what is its punishment?",
    ],
)
def test_substantive_ipc_questions_are_left_to_the_generator(
    question: str, sample_sources: list[Chunk]
) -> None:
    source = sample_sources[0].model_copy(update={"section_no": "103"})
    assert deterministic_mapping_answer(question, [_NOTE], [source]) is None


def test_llm_out_of_scope_verdict_is_not_overridden_by_the_keyword_fallback(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
) -> None:
    question = "What are the rules for patent infringement?"
    assert fallback_route(question).route != "out_of_scope"
    monkeypatch.setattr(
        "nyaya.llm.chat_json", MagicMock(return_value=RouteDecision(route="out_of_scope"))
    )
    generate = MagicMock()
    monkeypatch.setattr("nyaya.llm.chat", generate)
    retrieve = MagicMock()
    result = AgenticService(baseline_settings, retrieve).answer(question)
    assert result.answer == NOT_FOUND
    assert [event.node for event in result.trace] == ["route", "refuse"]
    retrieve.assert_not_called()
    generate.assert_not_called()


def test_grader_finding_nothing_relevant_triggers_a_retry_retrieval(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    source = sample_sources[0]
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="legal_question"),
                RelevanceGrade(relevant_ids=[]),
                RelevanceGrade(relevant_ids=[source.id]),
                GroundingGrade(grounded=True),
            ]
        ),
    )
    usage = TokenUsage(prompt_tokens=1, completion_tokens=1)
    monkeypatch.setattr(
        "nyaya.llm.chat",
        MagicMock(return_value=("Fact [Bharatiya Nyaya Sanhita, Section 318]", usage)),
    )
    retrieve = MagicMock(return_value=[source])
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000})
    result = AgenticService(settings, retrieve).answer("A legal question")
    assert retrieve.call_count == 2
    assert result.rewrites == 1
    assert result.grounded


def test_retries_are_bounded_and_counted_apart_from_the_initial_rewrite(
    monkeypatch: pytest.MonkeyPatch,
    baseline_settings: Settings,
    sample_sources: list[Chunk],
) -> None:
    monkeypatch.setattr(
        "nyaya.llm.chat_json",
        MagicMock(
            side_effect=[
                RouteDecision(route="legal_question"),
                *[RelevanceGrade(relevant_ids=[]) for _ in range(3)],
            ]
        ),
    )
    usage = TokenUsage(prompt_tokens=1, completion_tokens=1)
    monkeypatch.setattr("nyaya.llm.chat", MagicMock(return_value=(NOT_FOUND, usage)))
    retrieve = MagicMock(return_value=sample_sources[:1])
    settings = baseline_settings.model_copy(update={"graph_token_budget": 64000, "max_rewrites": 2})
    result = AgenticService(settings, retrieve).answer("A legal question")
    assert retrieve.call_count == 3
    assert result.rewrites == 2
    assert result.answer == NOT_FOUND


@pytest.mark.parametrize(
    "question",
    [
        "What is the punishment for multiple offences?",
        "Is arbitrary arrest an offence?",
        "Is a subsequent GSTIN dispute covered?",
    ],
)
def test_fallback_keywords_match_whole_words_only(question: str) -> None:
    assert fallback_route(question).route != "out_of_scope"


@pytest.mark.parametrize(
    "question", ["What are the RBI rules?", "Explain the RBI's circular", "Is GST payable?"]
)
def test_fallback_still_refuses_whole_word_keywords(question: str) -> None:
    assert fallback_route(question).route == "out_of_scope"


def test_mapping_table_is_parsed_once_per_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nyaya.graph.mapping import Mapping

    table = tmp_path / "mapping.csv"
    table.write_text(Path("data/ipc_bns_mapping.csv").read_text(encoding="utf-8"), encoding="utf-8")
    parsed = MagicMock(wraps=Mapping.model_validate)
    monkeypatch.setattr(Mapping, "model_validate", parsed)
    rewrite_query("IPC 420", table)
    first = parsed.call_count
    rewrite_query("IPC 302", table)
    assert first > 0
    assert parsed.call_count == first


def test_graph_is_compiled_once_and_reused_across_requests(
    monkeypatch: pytest.MonkeyPatch, baseline_settings: Settings
) -> None:
    from langgraph.graph import StateGraph

    compiled = MagicMock(wraps=StateGraph.compile, autospec=True)
    monkeypatch.setattr(StateGraph, "compile", lambda self, *a, **k: compiled(self, *a, **k))
    monkeypatch.setattr(
        "nyaya.llm.chat_json", MagicMock(return_value=RouteDecision(route="out_of_scope"))
    )
    service = AgenticService(baseline_settings, MagicMock())
    first = service.answer("Weather?")
    second = service.answer("Weather again?")
    assert first.answer == second.answer == NOT_FOUND
    assert compiled.call_count == 1
