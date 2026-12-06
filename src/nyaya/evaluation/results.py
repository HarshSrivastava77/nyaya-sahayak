import hashlib
import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import Field, JsonValue

from nyaya.models import AskResponse, Citation, DomainModel, UsageRecord

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: JsonValue) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class EvalConfig(DomainModel):
    mode: Literal["baseline", "hybrid", "agentic"] = "baseline"
    groq_fallback_enabled: bool = False
    judge_max_output_tokens: int = 1024
    rerank_model: str = ""
    graph_settings_sha256: str = ""
    mapping_sha256: str = ""
    seed: int
    llm_model: str
    judge_model: str
    embed_model: str
    generation_top_k: int = 5
    retrieval_eval_top_k: int = 10
    prompt_budget: int
    judge_prompt_budget: int
    max_output_tokens: int
    prices: dict[str, JsonValue]
    wrapper_max_attempts: int
    wrapper_timeout: float
    wrapper_retry_wait: float
    gold_sha256: str
    corpus_sha256: str
    index_sha256: str
    code_sha256: str
    packages: dict[str, str]
    judge_profile: str = "ragas-no-examples-relevancy-strictness-1"


class RetrievalResult(DomainModel):
    ranked: list[Citation]
    hit_at_1: bool
    hit_at_5: bool
    mrr_at_10: float = Field(ge=0, le=1)
    latency_ms: float = Field(ge=0)


class Attempt(DomainModel):
    item_id: str
    stage: Literal["answer", "ragas"]
    metric: str | None = None
    latency_ms: float = Field(ge=0)
    usage: list[UsageRecord]
    cost_inr: Decimal = Field(ge=0)
    error: str | None = None


class RunResult(DomainModel):
    schema_version: int = 1
    name: str
    config: EvalConfig
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    in_scope_count: int
    out_of_scope_count: int
    retrieval: dict[str, RetrievalResult] = Field(default_factory=dict)
    answers: dict[str, AskResponse] = Field(default_factory=dict)
    ragas: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    attempts: list[Attempt] = Field(default_factory=list)
    stops: list[str] = Field(default_factory=list)
    summary: dict[str, JsonValue] = Field(default_factory=dict)


class ResultStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix(".lock")
        try:
            stream = lock.open("x", encoding="utf-8")
        except FileExistsError:
            raise RuntimeError(
                "Evaluation run is locked; check for another running process"
            ) from None
        try:
            with stream:
                stream.write(str(os.getpid()))
            yield
        finally:
            lock.unlink()

    def load(self, fresh: RunResult) -> RunResult:
        if not self.path.exists():
            return fresh
        existing = RunResult.model_validate_json(self.path.read_text(encoding="utf-8"))
        if existing.name != fresh.name or existing.config != fresh.config:
            raise ValueError("Run configuration or source changed; choose a new --name")
        return existing

    def save(self, result: RunResult) -> None:
        result.updated_at = now()
        atomic_write(
            self.path, result.model_dump_json(indent=2, exclude_computed_fields=True) + "\n"
        )


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)
