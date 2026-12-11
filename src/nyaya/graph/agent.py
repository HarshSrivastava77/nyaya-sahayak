import logging
import re
from collections.abc import Callable
from contextvars import ContextVar
from decimal import Decimal
from threading import Lock
from time import monotonic, perf_counter
from typing import Any, Literal, TypeVar

from langgraph.graph import END, START, StateGraph
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field

from nyaya import llm
from nyaya.baseline import CITATION, validate_answer
from nyaya.config import Settings
from nyaya.cost import cost_inr, total_cost_inr
from nyaya.graph.mapping import normalize_legal_query, rewrite_query
from nyaya.graph.prompts import (
    BUDGET_EXHAUSTED,
    NOT_FOUND,
    REFUSAL_ANSWERS,
    agent_generation_messages,
    grounding_messages,
    relevance_messages,
    routing_messages,
)
from nyaya.models import (
    AskRequest,
    AskResponse,
    Chunk,
    Citation,
    DomainModel,
    TokenUsage,
    TraceEvent,
)
from nyaya.observability import Tracer
from nyaya.retrieval.rerank import HybridRetriever

Progress = Callable[[TraceEvent], None]
SchemaT = TypeVar("SchemaT", bound=BaseModel)
logger = logging.getLogger(__name__)
_MAPPING_NOTE = re.compile(
    r"IPC (?P<old>\d+[A-Za-z]?) maps to .*? Section (?P<new>\d+(?:\(\d+\))?): (?P<title>.+)"
)


class RouteDecision(DomainModel):
    route: Literal["legal_question", "section_lookup", "out_of_scope"]
    act: Literal["Bharatiya Nyaya Sanhita", "Consumer Protection Act"] | None = None
    normalized_query: str | None = Field(default=None, max_length=1000)


class RelevanceGrade(DomainModel):
    relevant_ids: list[str]


class GroundingGrade(DomainModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


_OUT_OF_SCOPE = re.compile(
    r"\b(?:rbi|bnss|bsa|gst|ipl|weather|income tax|divorce|trademark|medicine|supreme court)\b"
)


def fallback_route(question: str) -> RouteDecision:
    lowered = question.casefold()
    if _OUT_OF_SCOPE.search(lowered):
        return RouteDecision(route="out_of_scope")
    act = None
    if any(
        marker in lowered
        for marker in ("consumer", "advertisement", "central authority", "product liability")
    ):
        act = "Consumer Protection Act"
    elif any(marker in lowered for marker in ("bns", "bharatiya nyaya")):
        act = "Bharatiya Nyaya Sanhita"
    section_lookup = bool(
        re.search(
            r"\b(?:ipc|indian penal code|bns|bharatiya nyaya sanhita)\b|"
            r"\b(?:section|provision|provision no\.?|law)\s*\d+[a-z]?\b",
            lowered,
        )
    )
    return RouteDecision(
        route="section_lookup" if section_lookup else "legal_question",
        act=act,
        normalized_query=normalize_legal_query(question),
    )


def pack_agent_context(
    state: "GraphState", documents: list[Chunk], settings: Settings
) -> list[Chunk]:
    selected: list[Chunk] = []
    for document in documents:
        candidate = [*selected, document]
        messages = agent_generation_messages(
            state.question,
            candidate,
            state.mapping_notes,
            state.feedback,
            state.intent_query or None,
        )
        if llm.estimate_prompt_tokens(messages) <= settings.llm_prompt_token_budget:
            selected.append(document)
    if documents and not selected:
        raise llm.PromptBudgetExceeded("No complete source fits the full agent prompt")
    return selected


class GraphState(DomainModel):
    question: str
    route: str = "legal_question"
    act: str | None = None
    intent_query: str = ""
    rewritten_query: str = ""
    rewrites: int = 0
    documents: list[Chunk] = Field(default_factory=list)
    answer: str = NOT_FOUND
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = False
    regen: int = 0
    deterministic: bool = False
    model_refused: bool = False
    citation_fixed: bool = False
    feedback: list[str] = Field(default_factory=list)
    mapping_notes: list[str] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)


class RequestBudget:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.calls = 0
        self.tokens = 0
        self.deadline = monotonic() + settings.request_timeout_seconds

    def reserve(
        self,
        messages: list[ChatCompletionMessageParam],
        schema: type[BaseModel] | None = None,
        *,
        prompt_limit: int | None = None,
    ) -> None:
        if monotonic() > self.deadline:
            raise llm.RequestDeadlineExceeded("Request deadline passed")
        response_format = None
        if schema is not None:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": False,
                    "schema": schema.model_json_schema(),
                },
            }
        tokens = llm.estimate_prompt_tokens(messages, response_format)
        reserved = (tokens + self.settings.llm_max_output_tokens) * self.settings.llm_max_attempts
        if (
            tokens > (prompt_limit or self.settings.llm_prompt_token_budget)
            or self.calls >= self.settings.graph_max_calls
            or self.tokens + reserved > self.settings.graph_token_budget
        ):
            raise llm.PromptBudgetExceeded("Graph request budget exhausted")
        self.calls += 1
        self.tokens += reserved
        cost_inr(
            TokenUsage(prompt_tokens=0, completion_tokens=0),
            self.settings.llm_model,
            self.settings.model_prices_inr,
        )

    def structured(
        self,
        messages: list[ChatCompletionMessageParam],
        schema: type[SchemaT],
    ) -> SchemaT:
        settings = self.settings.model_copy(
            update={
                "llm_prompt_token_budget": self.settings.graph_judge_prompt_token_budget,
            }
        )
        self.reserve(messages, schema, prompt_limit=settings.llm_prompt_token_budget)
        return llm.chat_json(messages, schema, settings=settings)


def clean_citations(answer: str, sources: list[Chunk]) -> tuple[str, list[Citation], bool]:
    available = {(source.act.casefold(), source.section_no) for source in sources}
    normalized = answer.translate(str.maketrans({"【": "[", "】": "]"}))
    cleaned = CITATION.sub(
        lambda match: match[0] if (match[1].strip().casefold(), match[2]) in available else "",
        normalized,
    )
    text, citations, fixed = validate_answer(cleaned, sources)
    return text, citations, fixed or text != answer.strip()


_MAPPING_CUE = re.compile(r"\b(?:correspond\w*|counterparts?|equivalents?|replac\w+)\b", re.I)
_SUBSTANCE_CUE = re.compile(
    r"\b(?:explain|describe|define|definition|summari[sz]e|punishable|ingredients?)\b"
    r"|\bwhat (?:is|are) (?:the )?(?:punishment|penalty|penalties)\b"
    r"|\band\b.*\b(?:punishment|penalty|penalties)\b",
    re.I,
)
_MAPPING_FILLER = re.compile(
    r"\b(?:ipc|indian penal code|section|of|the|what|is|\d+[a-z]?)\b|[^\w]", re.I
)


def is_pure_mapping_question(question: str) -> bool:
    if not re.search(r"\b(?:IPC|Indian Penal Code)\b", question, re.I):
        return False
    if _SUBSTANCE_CUE.search(question):
        return False
    return bool(_MAPPING_CUE.search(question)) or not _MAPPING_FILLER.sub("", question)


def deterministic_mapping_answer(
    question: str, mapping_notes: list[str], sources: list[Chunk]
) -> str | None:
    if not is_pure_mapping_question(question):
        return None
    for note in mapping_notes:
        match = _MAPPING_NOTE.fullmatch(note)
        if match is None:
            continue
        source = next(
            (item for item in sources if item.section_no == match.group("new").split("(", 1)[0]),
            None,
        )
        if source is not None:
            return (
                f"IPC {match.group('old')} corresponds to {source.act} Section "
                f"{source.section_no}, {match.group('title')}. "
                f"[{source.act}, Section {source.section_no}]"
            )
    return None


class _Request:
    def __init__(self, budget: RequestBudget, progress: Progress | None) -> None:
        self.budget = budget
        self.progress = progress


_REQUEST: ContextVar[_Request] = ContextVar("agent_request")


def _budget() -> RequestBudget:
    return _REQUEST.get().budget


def _current() -> _Request:
    return _REQUEST.get()


class AgenticService:
    def __init__(
        self,
        settings: Settings,
        retriever: Callable[[str, int], list[Chunk]] | None = None,
    ) -> None:
        self.settings = settings
        self._retriever = retriever
        self._hybrid: HybridRetriever | None = None
        self._lock = Lock()
        self._tracer = Tracer(settings)
        self._graph = self._build_graph()

    def retrieve(self, query: str, k: int, act: str | None = None) -> list[Chunk]:
        if self._retriever is not None:
            return self._retriever(query, k)
        with self._lock:
            if self._hybrid is None:
                self._hybrid = HybridRetriever(self.settings)
            hybrid = self._hybrid
        return hybrid.retrieve(query, k, act=act)

    def _build_graph(self) -> Any:
        def route(state: GraphState) -> dict[str, Any]:
            try:
                decision = _budget().structured(routing_messages(state.question), RouteDecision)
            except llm.LLMResponseError:
                logger.warning("Structured route output failed; using deterministic fallback")
                decision = fallback_route(state.question)
            fallback = fallback_route(state.question)
            if decision.route != "out_of_scope" and decision.act is None and fallback.act:
                decision = decision.model_copy(update={"act": fallback.act})
            if not decision.normalized_query and fallback.route != "out_of_scope":
                decision = decision.model_copy(
                    update={"normalized_query": fallback.normalized_query}
                )
            intent_query = (decision.normalized_query or "").strip()
            if len(intent_query) > 1000:
                intent_query = ""
            return {"route": decision.route, "act": decision.act, "intent_query": intent_query}

        def rewrite(state: GraphState) -> dict[str, Any]:
            query, mappings = rewrite_query(state.question, self.settings.ipc_mapping_path)
            if state.intent_query and state.intent_query.casefold() not in query.casefold():
                query = f"{state.intent_query} {query}"
            retry = bool(state.rewritten_query)
            if retry:
                query += " statutory definition conditions punishment subsection"
            return {
                "rewritten_query": query,
                "mapping_notes": mappings,
                "rewrites": state.rewrites + int(retry),
            }

        def retrieve(state: GraphState) -> dict[str, Any]:
            docs = self.retrieve(
                state.rewritten_query or state.question,
                self.settings.top_k_rerank,
                state.act,
            )
            return {"documents": pack_agent_context(state, docs, self.settings)}

        def grade(state: GraphState) -> dict[str, Any]:
            if not state.documents:
                return {"documents": []}
            result = _budget().structured(
                relevance_messages(state.rewritten_query or state.question, state.documents),
                RelevanceGrade,
            )
            relevant = [doc for doc in state.documents if doc.id in result.relevant_ids]
            if relevant:
                return {"documents": relevant}
            if state.rewrites < self.settings.max_rewrites:
                return {"documents": []}
            # After the last retry a judge miss must not erase the retriever's only evidence.
            # Generation and grounding still validate any answer against these passages.
            return {"documents": state.documents}

        def generate(state: GraphState) -> dict[str, Any]:
            documents = pack_agent_context(state, state.documents, self.settings)
            mapping_answer = deterministic_mapping_answer(
                state.question, state.mapping_notes, documents
            )
            if mapping_answer is not None:
                text, citations, fixed = clean_citations(mapping_answer, documents)
                return {
                    "documents": documents,
                    "answer": text,
                    "citations": citations,
                    "citation_fixed": state.citation_fixed or fixed,
                    "regen": state.regen + 1,
                    "deterministic": True,
                }
            messages = agent_generation_messages(
                state.question,
                documents,
                state.mapping_notes,
                state.feedback,
                state.intent_query or None,
            )
            _budget().reserve(messages)
            answer, _ = llm.chat(messages, settings=self.settings)
            text, citations, fixed = clean_citations(answer, documents)
            return {
                "documents": documents,
                "answer": text,
                "citations": citations,
                "citation_fixed": state.citation_fixed or fixed,
                "regen": state.regen + 1,
                "deterministic": False,
                "model_refused": answer.strip() in REFUSAL_ANSWERS,
            }

        def ground(state: GraphState) -> dict[str, Any]:
            if state.answer == NOT_FOUND:
                return {"grounded": False, "feedback": ["Answer was unsupported or uncited"]}
            if state.deterministic:
                return {"grounded": True, "feedback": []}
            grade = _budget().structured(
                grounding_messages(
                    state.question,
                    state.answer,
                    state.documents,
                    state.mapping_notes,
                    state.intent_query or None,
                ),
                GroundingGrade,
            )
            return {
                "grounded": grade.grounded and not grade.unsupported_claims,
                "feedback": grade.unsupported_claims,
            }

        def refuse(state: GraphState) -> dict[str, Any]:
            return {"answer": NOT_FOUND, "citations": [], "grounded": False}

        def wrapped(
            name: str,
            node: Callable[[GraphState], dict[str, Any]],
        ) -> Callable[[GraphState], dict[str, Any]]:
            def run(state: GraphState) -> dict[str, Any]:
                begin = perf_counter()
                with self._tracer.span(
                    name,
                    generation=name
                    in {
                        "route",
                        "grade",
                        "generate",
                        "ground",
                    },
                ):
                    updates = node(state)
                event = TraceEvent(
                    node=name,
                    latency_ms=(perf_counter() - begin) * 1000,
                    calls=_budget().calls,
                )
                updates["trace"] = [*state.trace, event]
                progress = _current().progress
                if progress:
                    progress(event)
                return updates

            return run

        graph = StateGraph(GraphState)
        for name, node in (
            ("route", route),
            ("rewrite", rewrite),
            ("retrieve", retrieve),
            ("grade", grade),
            ("generate", generate),
            ("ground", ground),
            ("refuse", refuse),
        ):
            graph.add_node(name, wrapped(name, node))
        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            lambda s: "refuse" if s.route == "out_of_scope" else "rewrite",
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            lambda s: (
                "generate"
                if s.documents
                else "rewrite"
                if s.rewrites < self.settings.max_rewrites
                else "refuse"
            ),
        )
        graph.add_edge("generate", "ground")
        graph.add_conditional_edges(
            "ground",
            lambda s: (
                END
                if s.grounded
                else "generate"
                if s.regen < 2 and not s.model_refused
                else "refuse"
            ),
        )
        graph.add_edge("refuse", END)
        return graph.compile()

    def answer(self, question: str, progress: Progress | None = None) -> AskResponse:
        question = AskRequest(question=question).question
        started = perf_counter()
        budget = RequestBudget(self.settings)

        state = GraphState(question=question)
        with self._tracer.span("ask"), llm.capture_usage() as usage:
            token = _REQUEST.set(_Request(budget, progress))
            try:
                state = GraphState.model_validate(
                    self._graph.invoke(state, config={"recursion_limit": 24})
                )
            except llm.PromptBudgetExceeded:
                state = GraphState(
                    question=question,
                    route="budget_exhausted",
                    answer=BUDGET_EXHAUSTED,
                    trace=[TraceEvent(node="budget_exhausted")],
                )
            finally:
                _REQUEST.reset(token)
            cost = total_cost_inr(usage, self.settings.model_prices_inr)
        return AskResponse(
            answer=state.answer,
            citations=state.citations,
            sources=state.documents,
            route=state.route,
            latency_ms=(perf_counter() - started) * 1000,
            cost_inr=Decimal(cost),
            citation_fixed=state.citation_fixed,
            grounded=state.grounded,
            rewrites=state.rewrites,
            trace=state.trace,
            mapping_notes=state.mapping_notes,
        )

    def close(self) -> None:
        with self._lock:
            if self._hybrid is not None:
                self._hybrid.close()
                self._hybrid = None
            self._tracer.close()
