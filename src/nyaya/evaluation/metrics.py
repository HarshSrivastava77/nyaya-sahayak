from decimal import Decimal

from nyaya.evaluation.dataset import GoldItem
from nyaya.evaluation.results import METRICS, RetrievalResult, RunResult, percentile
from nyaya.graph.prompts import REFUSAL_ANSWERS
from nyaya.models import AskResponse, Chunk, Citation


def retrieval_result(row: GoldItem, chunks: list[Chunk], latency_ms: float) -> RetrievalResult:
    ranks = [
        i
        for i, chunk in enumerate(chunks[:10], 1)
        if chunk.act == row.expected_act and chunk.section_no in row.expected_sections
    ]
    return RetrievalResult(
        ranked=[Citation(act=c.act, section_no=c.section_no) for c in chunks[:10]],
        hit_at_1=bool(ranks and ranks[0] == 1),
        hit_at_5=bool(ranks and ranks[0] <= 5),
        mrr_at_10=1 / ranks[0] if ranks else 0,
        latency_ms=latency_ms,
    )


def is_refusal(response: AskResponse) -> bool:
    return response.answer.strip() in REFUSAL_ANSWERS


def summarize(result: RunResult, rows: list[GoldItem]) -> None:
    by_id = {row.id: row for row in rows}
    inside = [a for key, a in result.answers.items() if by_id[key].type == "in_scope"]
    outside = [a for key, a in result.answers.items() if by_id[key].type == "out_of_scope"]
    retrieval = list(result.retrieval.values())
    answers = list(result.answers.values())
    judged = sum(
        all(values.get(name) is not None for name in METRICS) for values in result.ragas.values()
    )
    summary = {
        "retrieval_completed": len(retrieval),
        "in_scope_total": result.in_scope_count,
        "out_of_scope_total": result.out_of_scope_count,
        "answers_completed": len(answers),
        "ragas_completed": judged,
        "complete": (
            len(retrieval) == result.in_scope_count
            and len(answers) == len(rows)
            and judged == result.in_scope_count
        ),
        "hit_at_1": sum(r.hit_at_1 for r in retrieval) / len(retrieval) if retrieval else None,
        "hit_at_5": sum(r.hit_at_5 for r in retrieval) / len(retrieval) if retrieval else None,
        "mrr_at_10": sum(r.mrr_at_10 for r in retrieval) / len(retrieval) if retrieval else None,
        "refusal_completed": len(outside),
        "refusal_correct": sum(is_refusal(a) for a in outside) / len(outside) if outside else None,
        "false_refusal_completed": len(inside),
        "false_refusal": sum(is_refusal(a) for a in inside) / len(inside) if inside else None,
        "citation_accuracy": (
            sum(
                any(
                    c.act == by_id[key].expected_act
                    and c.section_no in by_id[key].expected_sections
                    for c in answer.citations
                )
                for key, answer in result.answers.items()
                if by_id[key].type == "in_scope"
            )
            / len(inside)
            if inside
            else None
        ),
        "p50_latency_ms": percentile([a.latency_ms for a in answers], 0.50),
        "p95_latency_ms": percentile([a.latency_ms for a in answers], 0.95),
        "retrieval_p50_ms": percentile([r.latency_ms for r in retrieval], 0.50),
        "retrieval_p95_ms": percentile([r.latency_ms for r in retrieval], 0.95),
        "avg_cost_inr": (
            str(sum((a.cost_inr for a in answers), Decimal(0)) / len(answers)) if answers else None
        ),
        "total_attempt_cost_inr": str(sum((a.cost_inr for a in result.attempts), Decimal(0))),
        "prompt_tokens": sum(u.usage.prompt_tokens for a in result.attempts for u in a.usage),
        "completion_tokens": sum(
            u.usage.completion_tokens for a in result.attempts for u in a.usage
        ),
        "observed_completions": sum(len(a.usage) for a in result.attempts),
    }
    for metric in METRICS:
        values = [r[metric] for r in result.ragas.values() if r.get(metric) is not None]
        summary[metric] = sum(values) / len(values) if values else None
        summary[f"{metric}_count"] = len(values)
    result.summary = summary
