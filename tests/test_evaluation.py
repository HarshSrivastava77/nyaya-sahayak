from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from nyaya import llm
from nyaya.config import Settings
from nyaya.evaluation.budget import CallBudget, CallLimitReached
from nyaya.evaluation.dataset import load_gold
from nyaya.evaluation.judge import CachedJudge, make_metrics
from nyaya.evaluation.metrics import is_refusal, retrieval_result, summarize
from nyaya.evaluation.results import Attempt, ResultStore, RunResult, percentile
from nyaya.evaluation.runner import ROOT, make_config, make_table, run_stage, selection
from nyaya.graph.prompts import NOT_FOUND
from nyaya.models import AskResponse, Chunk, Citation, TokenUsage, UsageRecord


@pytest.fixture
def eval_settings(baseline_settings: Settings) -> Settings:
    return baseline_settings.model_copy(update={"eval_call_interval_seconds": 0})


def fresh(settings: Settings) -> RunResult:
    return RunResult(
        name="fixture",
        config=make_config(settings, "fixture-index"),
        in_scope_count=85,
        out_of_scope_count=15,
    )


def answer(sources: list[Chunk], text: str | None = None) -> AskResponse:
    return AskResponse(
        answer=text or "A supported fixture answer.",
        sources=sources,
        citations=[Citation(act=sources[0].act, section_no=sources[0].section_no)]
        if sources
        else [],
        route="baseline",
        latency_ms=10,
        cost_inr=Decimal("0.01"),
    )


def test_retrieval_requires_act_and_section_and_preserves_rank(
    sample_sources: list[Chunk],
) -> None:
    row = next(r for r in load_gold(ROOT / "eval/gold.jsonl") if r.id == "m01")
    wrong_act = sample_sources[0].model_copy(update={"act": "Consumer Protection Act"})
    ranked = [wrong_act, sample_sources[1], sample_sources[0]]
    scored = retrieval_result(row, ranked, 25)
    assert not scored.hit_at_1
    assert scored.hit_at_5
    assert scored.mrr_at_10 == pytest.approx(1 / 3)
    assert retrieval_result(row, [wrong_act], 1).mrr_at_10 == 0


def test_selection_is_reproducible_and_scope_filtered() -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")
    chosen = selection(rows, "retrieval", 42, 10)
    assert chosen == selection(rows, "ragas", 42, 10)
    assert chosen != selection(rows, "ragas", 43, 10)
    assert all(r.type == "in_scope" for r in chosen)
    assert len(selection(rows, "refusal", 42, None)) == 100


def test_mrr_uses_ten_results_even_when_top_five_misses(sample_sources: list[Chunk]) -> None:
    row = next(r for r in load_gold(ROOT / "eval/gold.jsonl") if r.id == "m01")
    result = retrieval_result(row, [sample_sources[1]] * 9 + [sample_sources[0]], 1)
    assert not result.hit_at_5
    assert result.mrr_at_10 == 0.1
    assert retrieval_result(row, [sample_sources[1]] * 10 + [sample_sources[0]], 1).mrr_at_10 == 0


def test_budget_paces_calls_and_stops_without_extra_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "nyaya.evaluation.budget.time.monotonic", MagicMock(side_effect=[10, 11, 25])
    )
    sleep = MagicMock()
    monkeypatch.setattr("nyaya.evaluation.budget.time.sleep", sleep)
    budget = CallBudget(2, 15)
    budget.reserve()
    budget.reserve()
    with pytest.raises(CallLimitReached):
        budget.reserve()
    sleep.assert_called_once_with(14)


def test_result_round_trip_preserves_token_usage_and_refuses_changed_config(
    eval_settings: Settings,
    tmp_path: Path,
) -> None:
    result = fresh(eval_settings)
    result.attempts.append(
        Attempt(
            item_id="d01",
            stage="answer",
            latency_ms=10,
            cost_inr=0,
            usage=[
                UsageRecord(
                    model=eval_settings.llm_model,
                    usage=TokenUsage(prompt_tokens=20, completion_tokens=4),
                )
            ],
        )
    )
    store = ResultStore(tmp_path / "fixture.json")
    with store.locked():
        store.save(result)
        assert store.load(fresh(eval_settings)).attempts == result.attempts
        changed = fresh(eval_settings.model_copy(update={"llm_max_output_tokens": 99}))
        with pytest.raises(ValueError, match="changed"):
            store.load(changed)
        with pytest.raises(RuntimeError, match="locked"), store.locked():
            pass
    assert not store.path.with_suffix(".lock").exists()


class Verdict(BaseModel):
    verdict: int


def test_judge_cache_avoids_second_call_and_invalidates_model_change(
    eval_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = MagicMock(return_value=Verdict(verdict=1))
    monkeypatch.setattr(llm, "chat_json", call)
    budget = CallBudget(2, 0)
    judge = CachedJudge(eval_settings, budget, tmp_path)
    assert judge.generate("rubric", Verdict).verdict == 1
    assert judge.generate("rubric", Verdict).verdict == 1
    assert call.call_count == 1
    assert judge.hits == 1 and budget.used == 1
    changed = CachedJudge(
        eval_settings.model_copy(update={"eval_judge_max_output_tokens": 3073}), budget, tmp_path
    )
    changed.generate("rubric", Verdict)
    assert call.call_count == 2
    args = call.call_args.kwargs
    assert args["model"] == eval_settings.judge_model
    assert args["settings"].llm_prompt_token_budget == eval_settings.eval_judge_prompt_token_budget


def test_zero_allowance_never_calls_judge(
    eval_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = MagicMock()
    monkeypatch.setattr(llm, "chat_json", call)
    with pytest.raises(CallLimitReached):
        CachedJudge(eval_settings, CallBudget(0, 0), tmp_path).generate("rubric", Verdict)
    call.assert_not_called()


def mock_judge(prompt: str, schema: type[BaseModel], **kwargs: object) -> BaseModel:
    payloads = {
        "StatementGeneratorOutput": {"statements": ["First claim", "Second claim"]},
        "NLIStatementOutput": {
            "statements": [
                {"statement": "First claim", "reason": "Supported", "verdict": 1},
                {"statement": "Second claim", "reason": "Unsupported", "verdict": 0},
            ]
        },
        "AnswerRelevanceOutput": {"question": "Fixture question?", "noncommittal": 0},
        "ContextPrecisionOutput": {"reason": "Relevant", "verdict": 1},
        "ContextRecallOutput": {
            "classifications": [
                {"statement": "First claim", "reason": "Supported", "attributed": 1},
                {"statement": "Second claim", "reason": "Unsupported", "attributed": 0},
            ]
        },
    }
    return schema.model_validate(payloads[schema.__name__])


def test_installed_ragas_metrics_use_wrapper_and_local_embeddings(
    eval_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = MagicMock(side_effect=mock_judge)
    monkeypatch.setattr(llm, "chat_json", call)
    embedder = MagicMock()
    embedder.embed.return_value = [[1.0, 0.0]]
    judge = CachedJudge(eval_settings, CallBudget(10, 0), tmp_path)
    metrics = make_metrics(judge, embedder)
    args = {
        "user_input": "Fixture question?",
        "response": "Two claims.",
        "retrieved_contexts": ["Source"],
        "reference": "Reference",
    }
    assert (
        metrics["faithfulness"]
        .score(**{k: args[k] for k in ("user_input", "response", "retrieved_contexts")})
        .value
        == 0.5
    )
    assert (
        metrics["answer_relevancy"]
        .score(user_input=args["user_input"], response=args["response"])
        .value
        == 1
    )
    for name, expected in (("context_precision", 1), ("context_recall", 0.5)):
        value = (
            metrics[name]
            .score(**{k: args[k] for k in ("user_input", "reference", "retrieved_contexts")})
            .value
        )
        assert value == pytest.approx(expected)
    assert call.call_count == 5
    assert metrics["faithfulness"].nli_statement_prompt.examples == []
    embedder.embed.assert_called_with(["Fixture question?"], query=True)


def test_mid_metric_resume_reuses_completed_subcalls(
    eval_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = MagicMock(side_effect=mock_judge)
    monkeypatch.setattr(llm, "chat_json", call)
    args = dict(user_input="Fixture question?", response="Claims", retrieved_contexts=["Source"])
    first = make_metrics(CachedJudge(eval_settings, CallBudget(1, 0), tmp_path), MagicMock())
    with pytest.raises(CallLimitReached):
        first["faithfulness"].score(**args)
    second = make_metrics(CachedJudge(eval_settings, CallBudget(1, 0), tmp_path), MagicMock())
    assert second["faithfulness"].score(**args).value == 0.5
    assert call.call_count == 2


def test_runners_preserve_other_stages_and_reuse_saved_answers(
    eval_settings: Settings,
    tmp_path: Path,
    sample_sources: list[Chunk],
) -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")[:2]
    result = fresh(eval_settings)
    store = ResultStore(tmp_path / "fixture.json")
    pipeline = MagicMock()
    pipeline.retrieve.return_value = sample_sources
    pipeline.service.answer.return_value = answer(sample_sources)
    options = dict(limit=None, max_calls=2, cache_dir=tmp_path / "cache")
    assert run_stage("retrieval", result, rows, pipeline, store, eval_settings, **options)
    assert run_stage("refusal", result, rows, pipeline, store, eval_settings, **options)
    assert len(result.retrieval) == 2 and len(result.answers) == 2
    assert run_stage(
        "refusal", result, rows, pipeline, store, eval_settings, **(options | {"max_calls": 0})
    )
    assert pipeline.service.answer.call_count == 2
    loaded = store.load(fresh(eval_settings))
    assert len(loaded.retrieval) == 2 and len(loaded.answers) == 2


def test_provider_failure_is_saved_and_does_not_become_a_refusal(
    eval_settings: Settings,
    tmp_path: Path,
) -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")[:1]
    result = fresh(eval_settings)
    pipeline = MagicMock()
    pipeline.service.answer.side_effect = llm.LLMRateLimitError(60)
    done = run_stage(
        "refusal",
        result,
        rows,
        pipeline,
        ResultStore(tmp_path / "fixture.json"),
        eval_settings,
        limit=None,
        max_calls=1,
        cache_dir=tmp_path / "cache",
    )
    assert not done
    assert result.answers == {}
    assert result.summary["false_refusal"] is None
    assert "LLMRateLimitError" in result.attempts[0].error


def test_incomplete_and_undefined_scores_are_not_fabricated_zero(
    eval_settings: Settings,
    tmp_path: Path,
    sample_sources: list[Chunk],
) -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")
    result = fresh(eval_settings)
    result.answers["d01"] = answer(sample_sources, NOT_FOUND)
    result.ragas["d01"] = {
        name: None
        for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    }
    summarize(result, rows)
    assert result.summary["faithfulness"] is None
    assert result.summary["ragas_completed"] == 0
    assert result.summary["false_refusal"] == 1
    assert not result.summary["complete"]
    assert not is_refusal(answer([], NOT_FOUND + " Here is a guessed answer."))
    ResultStore(tmp_path / "fixture.json").save(result)
    table = make_table(tmp_path)
    assert "partial" in table and "0/85" in table and "—" in table
    assert (tmp_path / "TABLE.md").read_text(encoding="utf-8") == table


def test_percentiles_use_linear_interpolation() -> None:
    assert percentile([], 0.5) is None
    assert percentile([10, 20], 0.5) == 15
    assert percentile([10, 20], 0.95) == 19.5


def test_budget_records_time_spent_throttling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "nyaya.evaluation.budget.time.monotonic", MagicMock(side_effect=[10, 11, 11])
    )
    monkeypatch.setattr("nyaya.evaluation.budget.time.sleep", MagicMock())
    budget = CallBudget(2, 15)
    budget.reserve()
    budget.reserve()
    assert budget.slept == 14


def test_agentic_answer_latency_excludes_throttle_sleep(
    eval_settings: Settings,
    tmp_path: Path,
    sample_sources: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nyaya.evaluation.budget.time.sleep", MagicMock())
    settings = eval_settings.model_copy(update={"eval_call_interval_seconds": 15})
    rows = load_gold(ROOT / "eval/gold.jsonl")[:1]
    result = fresh(settings)
    result.config = result.config.model_copy(update={"mode": "agentic"})
    pipeline = MagicMock()

    def agentic_answer(_question: str) -> AskResponse:
        reserve = llm._call_reservation.get()
        assert reserve is not None
        reserve()
        reserve()
        return answer(sample_sources).model_copy(update={"latency_ms": 40_000})

    pipeline.service.answer.side_effect = agentic_answer
    store = ResultStore(tmp_path / "fixture.json")
    options = dict(limit=None, max_calls=5, cache_dir=tmp_path / "cache")
    assert run_stage("refusal", result, rows, pipeline, store, settings, **options)
    stored = result.answers[rows[0].id].latency_ms
    assert stored == pytest.approx(25_000, abs=500)
    assert result.attempts[0].latency_ms < 1_000


def test_agentic_retrieval_eval_applies_the_routed_act_filter(
    monkeypatch: pytest.MonkeyPatch, eval_settings: Settings
) -> None:
    from nyaya.evaluation.runner import LocalPipeline

    service = MagicMock()
    monkeypatch.setattr("nyaya.evaluation.runner.get_client", MagicMock())
    monkeypatch.setattr("nyaya.evaluation.runner.AgenticService", MagicMock(return_value=service))
    pipeline = LocalPipeline(eval_settings, "agentic")
    pipeline.retrieve("What can a consumer do about a false advertisement?", 5)
    pipeline.retrieve("What is the punishment for cheating?", 5)
    first, second = service.retrieve.call_args_list
    assert first.args[2] == "Consumer Protection Act"
    assert second.args[2] is None
