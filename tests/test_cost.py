from decimal import Decimal

import pytest

from nyaya.cost import UnpricedModelError, cost_inr, total_cost_inr
from nyaya.models import ModelPrice, TokenUsage, UsageRecord


def test_cost_uses_separate_input_output_rates_without_rounding() -> None:
    prices = {"fixture": ModelPrice(input_inr_per_million=10, output_inr_per_million=30)}
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=200)
    assert cost_inr(usage, "fixture", prices) == Decimal("0.016")
    assert usage.total_tokens == 1200


def test_unknown_model_does_not_silently_report_zero_cost() -> None:
    with pytest.raises(UnpricedModelError):
        cost_inr(TokenUsage(prompt_tokens=1, completion_tokens=1), "unknown", {})


def test_total_cost_uses_each_calls_model() -> None:
    prices = {
        "free": ModelPrice(input_inr_per_million=0, output_inr_per_million=0),
        "fixture": ModelPrice(input_inr_per_million=10, output_inr_per_million=20),
    }
    records = [
        UsageRecord(model="free", usage=TokenUsage(prompt_tokens=1000, completion_tokens=100)),
        UsageRecord(model="fixture", usage=TokenUsage(prompt_tokens=100, completion_tokens=50)),
    ]
    assert total_cost_inr(records, prices) == Decimal("0.002")
