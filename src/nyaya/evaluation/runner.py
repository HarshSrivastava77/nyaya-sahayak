import argparse
import hashlib
import logging
import math
import random
import re
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from nyaya import llm
from nyaya.api.schemas import Mode
from nyaya.baseline import BaselineService
from nyaya.config import Settings, get_settings
from nyaya.cost import cost_inr, total_cost_inr
from nyaya.embeddings import DenseEmbedder
from nyaya.evaluation.budget import CallBudget, CallLimitReached
from nyaya.evaluation.dataset import GoldItem, load_gold
from nyaya.evaluation.metrics import retrieval_result, summarize
from nyaya.evaluation.results import (
    METRICS,
    Attempt,
    EvalConfig,
    ResultStore,
    RunResult,
    atomic_write,
    digest,
)
from nyaya.graph.agent import AgenticService, fallback_route
from nyaya.graph.mapping import rewrite_query
from nyaya.ingest.index import get_client
from nyaya.models import Chunk, TokenUsage
from nyaya.retrieval.hybrid import dense_search
from nyaya.retrieval.rerank import HybridRetriever

ROOT = Path(__file__).resolve().parents[3]
logger = logging.getLogger(__name__)
Stage = Literal["retrieval", "ragas", "refusal"]


class LocalPipeline:
    def __init__(self, settings: Settings, mode: Mode = "baseline") -> None:
        if settings.embed_model in {"text-embedding-3-small", "openai/text-embedding-3-small"}:
            raise ValueError("Evaluation currently requires a local embedding model")
        self.settings = settings
        self.mode = mode
        self.hybrid: HybridRetriever | None = None
        self.client = get_client(settings)
        self.embedder: DenseEmbedder | None = None
        self.service = (
            AgenticService(settings)
            if mode == "agentic"
            else BaselineService(
                settings,
                retriever=lambda query, k: self.retrieve(
                    query,
                    5 if mode == "baseline" else settings.top_k_rerank,
                ),
            )
        )

    def retrieve(self, question: str, k: int) -> list[Chunk]:
        if self.mode == "agentic":
            # Production also lets the LLM router name the Act; retrieval eval makes no provider
            # calls, so only the deterministic router's Act is applied here.
            act = fallback_route(question).act
            question, _ = rewrite_query(question, self.settings.ipc_mapping_path)
            return self.service.retrieve(question, k, act)
        if self.mode == "hybrid":
            if self.hybrid is None:
                self.hybrid = HybridRetriever(self.settings)
            return self.hybrid.retrieve(question, k)
        if self.embedder is None:
            self.embedder = DenseEmbedder(self.settings)
        return dense_search(
            question, k, client=self.client, embedder=self.embedder, settings=self.settings
        )

    def index_fingerprint(self) -> str:
        points: dict[str, Chunk] = {}
        offset = None
        while True:
            batch, offset = self.client.scroll(
                self.settings.qdrant_collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in batch:
                chunk = Chunk.model_validate(point.payload)
                if chunk.id != str(point.id) or chunk.id in points:
                    raise ValueError("Index has duplicate or inconsistent source IDs")
                points[chunk.id] = chunk
            if offset is None:
                break
        expected = [
            Chunk.model_validate_json(line)
            for line in (ROOT / "data/chunks.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if not points or points != {chunk.id: chunk for chunk in expected}:
            raise ValueError("Index payloads differ from data/chunks.jsonl; check ingestion")
        info = self.client.get_collection(self.settings.qdrant_collection)
        return digest(
            {
                "points": [points[key].model_dump(mode="json") for key in sorted(points)],
                "metadata": info.config.metadata,
                "vectors": info.config.params.model_dump(mode="json"),
            }
        )

    def close(self) -> None:
        self.service.close()
        self.client.close()
        if self.embedder is not None:
            self.embedder.close()
        if self.hybrid is not None:
            self.hybrid.close()


def make_config(
    settings: Settings,
    index_sha256: str,
    mode: Mode = "baseline",
    gold_path: Path | None = None,
) -> EvalConfig:
    paths = sorted((ROOT / "src/nyaya").rglob("*.py")) + sorted((ROOT / "eval").glob("*.py"))
    code = hashlib.sha256()
    for path in paths:
        code.update(str(path.relative_to(ROOT)).replace("\\", "/").encode())
        code.update(path.read_bytes())
    return EvalConfig(
        mode=mode,
        groq_fallback_enabled=(
            any(model.startswith("groq/") for model in (settings.llm_model, settings.judge_model))
            and bool(settings.groq_fallback_api_key.get_secret_value().strip())
            and settings.groq_fallback_api_key.get_secret_value().strip()
            != settings.groq_api_key.get_secret_value().strip()
        ),
        generation_top_k=5 if mode == "baseline" else settings.top_k_rerank,
        judge_max_output_tokens=settings.eval_judge_max_output_tokens,
        rerank_model="" if mode == "baseline" else settings.rerank_model,
        graph_settings_sha256=digest(
            {
                "calls": settings.graph_max_calls,
                "tokens": settings.graph_token_budget,
                "rewrites": settings.max_rewrites,
                "retrieve": settings.top_k_retrieve,
                "judge_prompt": settings.graph_judge_prompt_token_budget,
            }
        ),
        mapping_sha256=hashlib.sha256(settings.ipc_mapping_path.read_bytes()).hexdigest(),
        seed=settings.eval_seed,
        llm_model=settings.llm_model,
        judge_model=settings.judge_model,
        embed_model=settings.embed_model,
        prompt_budget=settings.llm_prompt_token_budget,
        judge_prompt_budget=settings.eval_judge_prompt_token_budget,
        max_output_tokens=settings.llm_max_output_tokens,
        prices={k: v.model_dump(mode="json") for k, v in settings.model_prices_inr.items()},
        wrapper_max_attempts=settings.llm_max_attempts,
        wrapper_timeout=settings.llm_timeout_seconds,
        wrapper_retry_wait=settings.llm_max_retry_wait_seconds,
        gold_sha256=hashlib.sha256(
            (gold_path or ROOT / "eval/gold.jsonl").read_bytes()
        ).hexdigest(),
        corpus_sha256=hashlib.sha256((ROOT / "eval/corpus.json").read_bytes()).hexdigest(),
        index_sha256=index_sha256,
        code_sha256=code.hexdigest(),
        packages={
            name: version(name)
            for name in ("ragas", "openai", "qdrant-client", "fastembed", "pydantic", "tiktoken")
        },
    )


def selection(rows: list[GoldItem], stage: Stage, seed: int, limit: int | None) -> list[GoldItem]:
    selected = [r for r in rows if stage == "refusal" or r.type == "in_scope"]
    random.Random(seed).shuffle(selected)
    return selected[:limit] if limit is not None else selected


def elapsed_ms(started: float, budget: CallBudget, slept_before: float) -> float:
    """Wall time since `started`, without the pacing sleeps the budget added."""
    return max(0.0, (perf_counter() - started) * 1000 - (budget.slept - slept_before) * 1000)


def safe_error(error: Exception) -> str:
    if isinstance(error, llm.LLMError):
        return f"{type(error).__name__}: {error}"
    return type(error).__name__


def run_stage(
    stage: Stage,
    result: RunResult,
    rows: list[GoldItem],
    pipeline: LocalPipeline,
    store: ResultStore,
    settings: Settings,
    *,
    limit: int | None,
    max_calls: int,
    cache_dir: Path,
) -> bool:
    budget = CallBudget(max_calls, settings.eval_call_interval_seconds)
    selected = selection(rows, stage, settings.eval_seed, limit)
    metrics: dict[str, Any] | None = None
    metric_failed = False
    try:
        for row in selected:
            if stage == "retrieval":
                if row.id not in result.retrieval:
                    started = perf_counter()
                    chunks = pipeline.retrieve(row.question, 10)
                    result.retrieval[row.id] = retrieval_result(
                        row, chunks, (perf_counter() - started) * 1000
                    )
                summarize(result, rows)
                store.save(result)
                logger.info("retrieval %s: saved", row.id)
                continue
            if row.id not in result.answers:
                cost_inr(
                    TokenUsage(prompt_tokens=0, completion_tokens=0),
                    settings.llm_model,
                    settings.model_prices_inr,
                )
                if result.config.mode != "agentic":
                    budget.reserve()
                started = perf_counter()
                slept_before = budget.slept
                failure: str | None = None
                with llm.capture_usage() as usage:
                    try:
                        with (
                            llm.limit_calls(budget.reserve)
                            if result.config.mode == "agentic"
                            else nullcontext()
                        ):
                            response = pipeline.service.answer(row.question)
                            result.answers[row.id] = response.model_copy(
                                update={
                                    "latency_ms": max(
                                        0.0,
                                        response.latency_ms - (budget.slept - slept_before) * 1000,
                                    )
                                }
                            )
                    except Exception as error:
                        failure = safe_error(error)
                        raise
                    finally:
                        result.attempts.append(
                            Attempt(
                                item_id=row.id,
                                stage="answer",
                                usage=usage,
                                latency_ms=elapsed_ms(started, budget, slept_before),
                                cost_inr=total_cost_inr(usage, settings.model_prices_inr),
                                error=failure,
                            )
                        )
                        summarize(result, rows)
                        store.save(result)
                logger.info("answer %s: saved", row.id)
            if stage == "refusal":
                continue
            answer = result.answers[row.id]
            scores = result.ragas.setdefault(row.id, {})
            if not answer.sources:
                scores.update({name: None for name in METRICS})
                logger.info("ragas %s: undefined without context", row.id)
                continue
            if metrics is None:
                from nyaya.evaluation.judge import CachedJudge, make_metrics

                if pipeline.embedder is None:
                    pipeline.embedder = DenseEmbedder(settings)
                judge = CachedJudge(settings, budget, cache_dir)
                metrics = make_metrics(judge, pipeline.embedder)
            for name in METRICS:
                if name in scores:
                    continue
                started = perf_counter()
                slept_before = budget.slept
                failure = None
                with llm.capture_usage() as usage:
                    try:
                        arguments: dict[str, Any] = {"user_input": row.question}
                        if name in {"faithfulness", "answer_relevancy"}:
                            arguments["response"] = answer.answer
                        if name != "answer_relevancy":
                            arguments["retrieved_contexts"] = [s.text for s in answer.sources]
                        if name in {"context_precision", "context_recall"}:
                            arguments["reference"] = row.reference_answer
                        score = float(metrics[name].score(**arguments).value)
                        if not math.isfinite(score):
                            scores[name] = None
                        elif not (-1 if name == "answer_relevancy" else 0) <= score <= 1:
                            raise ValueError("Metric score is outside its allowed range")
                        else:
                            scores[name] = score
                    except llm.LLMResponseError as error:
                        failure = safe_error(error)
                        metric_failed = True
                        result.stops.append(f"ragas {row.id} {name}: {failure}")
                        continue
                    except Exception as error:
                        failure = safe_error(error)
                        raise
                    finally:
                        result.attempts.append(
                            Attempt(
                                item_id=row.id,
                                stage="ragas",
                                metric=name,
                                usage=usage,
                                latency_ms=elapsed_ms(started, budget, slept_before),
                                cost_inr=total_cost_inr(usage, settings.model_prices_inr),
                                error=failure,
                            )
                        )
                        summarize(result, rows)
                        store.save(result)
                logger.info("ragas %s %s: saved", row.id, name)
    except CallLimitReached:
        result.stops.append(f"{stage}: call allowance reached; resume with the same run name")
        return False
    except Exception as error:
        result.stops.append(f"{stage}: {safe_error(error)}")
        return False
    finally:
        summarize(result, rows)
        store.save(result)
    return not metric_failed


def main(stage: Stage) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "hybrid", "agentic"], default="baseline")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval/gold.jsonl")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.name):
        parser.error("Use a simple run name of at most 64 characters")
    if (args.limit is not None and args.limit < 1) or (
        args.max_calls is not None and args.max_calls < 0
    ):
        parser.error("--limit must be positive and --max-calls nonnegative")
    settings = get_settings()
    rows = load_gold(
        args.dataset,
        require_full=args.dataset.resolve() == (ROOT / "eval/gold.jsonl").resolve(),
    )
    if args.dry_run:
        chosen = selection(rows, stage, settings.eval_seed, args.limit)
        logger.info(
            "%s: %s items; seed=%s; no services contacted", stage, len(chosen), settings.eval_seed
        )
        logger.info("Selected IDs: %s", ", ".join(row.id for row in chosen))
        return
    pipeline = LocalPipeline(settings, args.mode)
    try:
        store = ResultStore(ROOT / f"eval/results/{args.name}.json")
        with store.locked():
            fresh = RunResult(
                name=args.name,
                config=make_config(settings, pipeline.index_fingerprint(), args.mode, args.dataset),
                in_scope_count=sum(r.type == "in_scope" for r in rows),
                out_of_scope_count=sum(r.type == "out_of_scope" for r in rows),
            )
            result = store.load(fresh)
            done = run_stage(
                stage,
                result,
                rows,
                pipeline,
                store,
                settings,
                limit=args.limit,
                max_calls=settings.eval_max_calls if args.max_calls is None else args.max_calls,
                cache_dir=ROOT / "eval/.cache/judge",
            )
            logger.info(
                "Saved %s; complete=%s", store.path.relative_to(ROOT), result.summary["complete"]
            )
            if not done:
                logger.warning(result.stops[-1])
                raise SystemExit(2)
    finally:
        pipeline.close()


def make_table(directory: Path = ROOT / "eval/results") -> str:
    lines = [
        "| Run | Status | Retrieval n | Answers n | RAGAS n | Hit@1 | Hit@5 | MRR@10 | "
        "Faithfulness | Relevancy | Context precision | Context recall | Citation accuracy | "
        "Refusal correct | False refusal | p50 ms | p95 ms | Avg answer INR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path in sorted(directory.glob("*.json")):
        result = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
        summary = result.summary
        keys = [
            "hit_at_1",
            "hit_at_5",
            "mrr_at_10",
            *METRICS,
            "citation_accuracy",
            "refusal_correct",
            "false_refusal",
            "p50_latency_ms",
            "p95_latency_ms",
            "avg_cost_inr",
        ]
        cells = [
            result.name,
            "complete" if summary["complete"] else "partial",
            f"{summary['retrieval_completed']}/{result.in_scope_count}",
            f"{summary['answers_completed']}/{result.in_scope_count + result.out_of_scope_count}",
            f"{summary['ragas_completed']}/{result.in_scope_count}",
        ]
        for key in keys:
            value = summary.get(key)
            cells.append("—" if value is None else f"{float(value):.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Missing scores are not zero. Partial rows are not full benchmark results.",
            "Each RAGAS metric has its own scored-item count in the run JSON; undefined scores "
            "are excluded from its mean. RAGAS n counts items with four numeric scores.",
            "Answer latency and average cost cover successful saved answers, including refusals; "
            "judge timings and all observed completion costs (including failed attempts) are "
            "recorded separately in JSON. Refusal rates cover only completed answers "
            "in each scope.",
            "",
        ]
    )
    text = "\n".join(lines)
    atomic_write(directory / "TABLE.md", text)
    return text
