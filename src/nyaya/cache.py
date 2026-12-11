import hashlib
import logging
import math
import re
from decimal import Decimal
from pathlib import Path
from threading import Lock
from time import time

from pydantic import Field, ValidationError
from redis import Redis, RedisError

from nyaya import llm
from nyaya.config import Settings
from nyaya.cost import cost_inr
from nyaya.embeddings import DenseEmbedder
from nyaya.graph.prompts import NOT_FOUND, cache_equivalence_messages
from nyaya.models import AskResponse, DomainModel, TokenUsage

logger = logging.getLogger(__name__)


class CacheEntry(DomainModel):
    question: str
    vector: list[float] = Field(min_length=1)
    response: AskResponse


class CacheEquivalence(DomainModel):
    equivalent: bool


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not all(math.isfinite(v) for v in [*left, *right]):
        return -1
    norm = math.sqrt(sum(v * v for v in left) * sum(v * v for v in right))
    return sum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else -1


def signature(question: str) -> tuple[list[str], bool]:
    return sorted(re.findall(r"\b\d+[A-Za-z]*\b", question)), bool(
        re.search(r"\b(?:not|no|never|without|except)\b|n't\b", question, re.I)
    )


class AnswerCache:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = Redis.from_url(
            settings.redis_url.get_secret_value(),
            decode_responses=True,
            socket_timeout=1,
            socket_connect_timeout=1,
        )
        identity = hashlib.sha256()
        identity.update(
            settings.model_dump_json(
                exclude={
                    "groq_api_key",
                    "groq_fallback_api_key",
                    "ui_proxy_key",
                    "openai_api_key",
                    "qdrant_api_key",
                    "redis_url",
                    "langfuse_secret_key",
                    "langfuse_public_key",
                    "rate_limit_storage_uri",
                }
            ).encode()
        )
        for path in sorted(Path(__file__).parent.rglob("*.py")) + [
            Path("data/chunks.jsonl"),
            settings.ipc_mapping_path,
        ]:
            if path.is_file():
                identity.update(path.read_bytes())
        self.prefix = f"nyaya:{identity.hexdigest()[:24]}:"
        self._embedder: DenseEmbedder | None = None
        self._lock = Lock()

    def _key(self, question: str) -> str:
        normalized = " ".join(question.casefold().split())
        return self.prefix + hashlib.sha256(normalized.encode()).hexdigest()

    def _vector(self, question: str) -> list[float]:
        with self._lock:
            if self._embedder is None:
                self._embedder = DenseEmbedder(self.settings)
            embedder = self._embedder
        return embedder.embed([question], query=True)[0]

    def get(self, question: str) -> AskResponse | None:
        if not self.settings.cache_enabled:
            return None
        try:
            exact = self.client.get(self._key(question))
            if exact:
                return CacheEntry.model_validate_json(exact).response.model_copy(
                    update={"cached": True, "cost_inr": Decimal(0)},
                )
            keys = self.client.zrange(self.prefix + "entries", -self.settings.cache_max_entries, -1)
            if not keys:
                return None
            vector = self._vector(question)
            candidates = []
            for value in self.client.mget(keys):
                if value:
                    entry = CacheEntry.model_validate_json(value)
                    if signature(question) == signature(entry.question):
                        score = cosine(vector, entry.vector)
                        if score >= self.settings.cache_similarity:
                            candidates.append((score, entry))
            if candidates:
                entry = max(candidates, key=lambda item: item[0])[1]
                cost_inr(
                    TokenUsage(prompt_tokens=0, completion_tokens=0),
                    self.settings.llm_model,
                    self.settings.model_prices_inr,
                )
                equivalent = llm.chat_json(
                    cache_equivalence_messages(entry.question, question),
                    CacheEquivalence,
                    settings=self.settings,
                )
                if equivalent.equivalent:
                    return entry.response.model_copy(
                        update={"cached": True, "cost_inr": Decimal(0)}
                    )
        except (RedisError, OSError, ValueError, ValidationError, llm.LLMError):
            logger.warning("Answer cache read unavailable")
        return None

    def put(self, question: str, response: AskResponse) -> None:
        if (
            not self.settings.cache_enabled
            or not response.grounded
            or response.answer == NOT_FOUND
            or response.route == "out_of_scope"
        ):
            return
        try:
            entry = CacheEntry(question=question, vector=self._vector(question), response=response)
            key = self._key(question)
            index = self.prefix + "entries"
            with self.client.pipeline() as pipeline:
                pipeline.set(key, entry.model_dump_json(), ex=self.settings.cache_ttl_seconds)
                pipeline.zadd(index, {key: time()})
                pipeline.zremrangebyrank(index, 0, -self.settings.cache_max_entries - 1)
                pipeline.expire(index, self.settings.cache_ttl_seconds)
                pipeline.execute()
        except (RedisError, OSError, ValueError):
            logger.warning("Answer cache write unavailable")

    def close(self) -> None:
        self.client.close()
        if self._embedder is not None:
            self._embedder.close()
