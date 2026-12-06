import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from nyaya import llm
from nyaya.config import Settings
from nyaya.cost import total_cost_inr

logger = logging.getLogger(__name__)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
        fields.update(getattr(record, "request_metrics", {}))
        return json.dumps(fields, default=str)


def configure_logging(settings: Settings) -> None:
    if settings.app_env == "production":
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logging.getLogger().handlers = [handler]
        logging.getLogger().setLevel(logging.INFO)


class Tracer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: Any = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            from langfuse import Langfuse

            self.client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                base_url=settings.langfuse_host,
            )

    @contextmanager
    def span(self, name: str, *, generation: bool = False) -> Iterator[None]:
        context = None
        observation = None
        if self.client is not None:
            try:
                context = self.client.start_as_current_observation(
                    name=name,
                    as_type="generation" if generation else "span",
                    **({"model": self.settings.llm_model} if generation else {}),
                )
                observation = context.__enter__()
            except Exception:
                context = None
                logger.warning("Tracing unavailable")
        try:
            with llm.capture_usage() as usage:
                yield
        finally:
            if context is not None:
                try:
                    if generation and observation is not None:
                        observation.update(
                            usage_details={
                                "input": sum(record.usage.prompt_tokens for record in usage),
                                "output": sum(record.usage.completion_tokens for record in usage),
                            },
                            metadata={
                                "configured_cost_inr": str(
                                    total_cost_inr(
                                        usage,
                                        self.settings.model_prices_inr,
                                    )
                                ),
                            },
                        )
                    context.__exit__(None, None, None)
                except Exception:
                    logger.warning("Tracing export unavailable")

    def close(self) -> None:
        if self.client is not None:
            self.client.shutdown()
