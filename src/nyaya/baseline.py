import logging
import re
from collections.abc import Callable
from decimal import Decimal
from functools import lru_cache
from threading import Lock
from time import perf_counter

from qdrant_client import QdrantClient

from nyaya import llm
from nyaya.config import Settings, get_settings
from nyaya.cost import cost_inr
from nyaya.embeddings import DenseEmbedder
from nyaya.graph.mapping import normalize_legal_query
from nyaya.graph.prompts import NOT_FOUND, REFUSAL_ANSWERS, generation_messages
from nyaya.ingest.index import get_client
from nyaya.models import AskRequest, AskResponse, Chunk, Citation, TokenUsage
from nyaya.retrieval.hybrid import dense_search

logger = logging.getLogger(__name__)
CITATION = re.compile(
    r"\[([^\[\]\n]+?),\s*Section\s+(\d+(?:\.\d+)*[A-Za-z]?)(?:\(\w+\))*\]", re.IGNORECASE
)
_CITATION_LABEL = re.compile(r"\[[^\[\]\n]*\bSection\b[^\[\]\n]*\]", re.IGNORECASE)
_PROSE_CITATION = re.compile(
    r"(?<!\[)\b(?P<act>Bharatiya Nyaya Sanhita|Consumer Protection Act)\b"
    r"(?:,\s*Chapter\s+[IVXLCDM]+)?\s*,\s*Section\s+"
    r"(?P<section>\d+(?:\.\d+)*[A-Za-z]?)",
    re.IGNORECASE,
)


def pack_context(question: str, chunks: list[Chunk], settings: Settings) -> list[Chunk]:
    selected: list[Chunk] = []
    for chunk in chunks:
        candidate = [*selected, chunk]
        if llm.estimate_prompt_tokens(generation_messages(question, candidate)) <= (
            settings.llm_prompt_token_budget
        ):
            selected.append(chunk)
    if chunks and not selected:
        raise llm.PromptBudgetExceeded("No complete source chunk fits the configured prompt budget")
    return selected


def validate_answer(answer: str, sources: list[Chunk]) -> tuple[str, list[Citation], bool]:
    answer = answer.strip()
    original_answer = answer
    answer = answer.translate(str.maketrans({"【": "[", "】": "]"}))
    available = {(source.act.casefold(), source.section_no): source.act for source in sources}

    def canonicalize_prose_citation(match: re.Match[str]) -> str:
        key = (match["act"].strip().casefold(), match["section"])
        act = available.get(key)
        return f"[{act}, Section {match['section']}]" if act is not None else match.group(0)

    answer = _PROSE_CITATION.sub(canonicalize_prose_citation, answer)
    if answer in REFUSAL_ANSWERS:
        return NOT_FOUND, [], False
    matches = list(CITATION.finditer(answer))
    if (
        not matches
        or len(_CITATION_LABEL.findall(answer)) != len(matches)
        or any((match[1].strip().casefold(), match[2]) not in available for match in matches)
    ):
        return NOT_FOUND, [], True
    citations: list[Citation] = []

    def canonical(match: re.Match[str]) -> str:
        act = available[(match[1].strip().casefold(), match[2])]
        citation = Citation(act=act, section_no=match[2])
        if citation not in citations:
            citations.append(citation)
        return f"[{act}, Section {match[2]}]"

    normalized = CITATION.sub(canonical, answer)
    return normalized, citations, normalized != original_answer


class BaselineService:
    def __init__(
        self,
        settings: Settings | None = None,
        retriever: Callable[[str, int], list[Chunk]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self._lock = Lock()
        self._dense: DenseEmbedder | None = None
        self._client: QdrantClient | None = None

    def _retrieve(self, question: str) -> list[Chunk]:
        query = normalize_legal_query(question)
        if query == question.casefold():
            query = question
        if self.retriever is not None:
            return self.retriever(query, 5)
        if self._dense is None:
            self._dense = DenseEmbedder(self.settings)
        if self._client is None:
            self._client = get_client(self.settings)
        return dense_search(
            query,
            5,
            client=self._client,
            embedder=self._dense,
            settings=self.settings,
        )

    def answer(self, question: str) -> AskResponse:
        started = perf_counter()
        question = AskRequest(question=question).question
        with self._lock:
            retrieved = self._retrieve(question)
            sources = pack_context(question, retrieved, self.settings)
            cost = Decimal(0)
            answer, citations, fixed = NOT_FOUND, [], False
            if sources:
                cost_inr(
                    TokenUsage(prompt_tokens=0, completion_tokens=0),
                    self.settings.llm_model,
                    self.settings.model_prices_inr,
                )
                text, usage = llm.chat(
                    generation_messages(question, sources),
                    settings=self.settings,
                )
                cost = cost_inr(usage, self.settings.llm_model, self.settings.model_prices_inr)
                answer, citations, fixed = validate_answer(text, sources)
            response = AskResponse(
                answer=answer,
                citations=citations,
                sources=sources,
                route="baseline",
                latency_ms=(perf_counter() - started) * 1000,
                cost_inr=cost,
                citation_fixed=fixed,
            )
            logger.info(
                "Baseline answer",
                extra={
                    "retrieved": len(retrieved),
                    "context_sources": len(sources),
                    "latency_ms": response.latency_ms,
                    "citation_fixed": fixed,
                },
            )
            return response

    def close(self) -> None:
        with self._lock:
            if self._dense is not None:
                self._dense.close()
                self._dense = None
            if self._client is not None:
                self._client.close()
                self._client = None


@lru_cache(maxsize=1)
def get_baseline_service() -> BaselineService:
    return BaselineService()


def baseline_answer(question: str, *, service: BaselineService | None = None) -> AskResponse:
    return (service or get_baseline_service()).answer(question)
