from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from nyaya import llm
from nyaya.config import Settings
from nyaya.models import ModelPrice, TokenUsage, UsageRecord
from nyaya.observability import Tracer


def test_trace_records_nested_usage_and_keeps_inr_out_of_usd_cost_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = MagicMock()
    monkeypatch.setattr("langfuse.Langfuse", factory)
    settings = Settings(
        _env_file=None, langfuse_public_key="fixture-public", langfuse_secret_key="fixture-secret"
    )
    settings.model_prices_inr = {
        settings.llm_model: ModelPrice(
            input_inr_per_million=Decimal(1), output_inr_per_million=Decimal(2)
        )
    }
    tracer = Tracer(settings)
    with tracer.span("generate", generation=True), llm.capture_usage() as records:
        records.append(
            UsageRecord(
                model=settings.llm_model, usage=TokenUsage(prompt_tokens=100, completion_tokens=20)
            )
        )
    observation = (
        factory.return_value.start_as_current_observation.return_value.__enter__.return_value
    )
    values = observation.update.call_args.kwargs
    assert values["usage_details"] == {"input": 100, "output": 20}
    assert values["metadata"]["configured_cost_inr"] == "0.00014"
    assert "cost_details" not in values
    tracer.close()
    factory.return_value.shutdown.assert_called_once()
