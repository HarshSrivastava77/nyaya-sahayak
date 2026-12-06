import asyncio
import os
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from nyaya import llm
from nyaya.config import Settings
from nyaya.cost import cost_inr
from nyaya.evaluation.budget import CallBudget
from nyaya.evaluation.results import atomic_write, digest
from nyaya.graph.prompts import evaluation_judge_messages
from nyaya.models import TokenUsage

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402

from nyaya.embeddings import DenseEmbedder  # noqa: E402

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class CachedJudge(InstructorBaseRagasLLM):
    def __init__(self, settings: Settings, budget: CallBudget, cache_dir: Path) -> None:
        self.settings = settings.model_copy(
            update={
                "llm_prompt_token_budget": settings.eval_judge_prompt_token_budget,
                "llm_max_output_tokens": settings.eval_judge_max_output_tokens,
            }
        )
        self.budget = budget
        self.cache_dir = cache_dir
        self.hits = 0

    def generate(self, prompt: str, response_model: type[ResponseT]) -> ResponseT:
        config = self.settings
        key = digest(
            {
                "adapter": "ragas-0.4.4-v1",
                "model": config.judge_model,
                "prompt": prompt,
                "schema": response_model.model_json_schema(),
                "prompt_budget": config.llm_prompt_token_budget,
                "max_output_tokens": config.llm_max_output_tokens,
            }
        )
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return response_model.model_validate_json(path.read_text(encoding="utf-8"))
        cost_inr(
            TokenUsage(prompt_tokens=0, completion_tokens=0),
            config.judge_model,
            config.model_prices_inr,
        )
        self.budget.reserve()
        response = llm.chat_json(
            evaluation_judge_messages(prompt),
            response_model,
            model=config.judge_model,
            settings=config,
        )
        atomic_write(path, response.model_dump_json() + "\n")
        return response

    async def agenerate(self, prompt: str, response_model: type[ResponseT]) -> ResponseT:
        return await asyncio.to_thread(self.generate, prompt, response_model)


class LocalJudgeEmbeddings(BaseRagasEmbedding):
    def __init__(self, embedder: DenseEmbedder) -> None:
        super().__init__()
        self.embedder = embedder

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embedder.embed([text], query=True)[0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_text(text)


def make_metrics(judge: CachedJudge, embedder: DenseEmbedder) -> dict[str, Any]:
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(
            llm=judge, embeddings=LocalJudgeEmbeddings(embedder), strictness=1
        ),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }
    for metric in metrics.values():
        for name in ("prompt", "statement_generator_prompt", "nli_statement_prompt"):
            prompt = getattr(metric, name, None)
            if prompt is not None:
                prompt.examples = []
    return metrics
