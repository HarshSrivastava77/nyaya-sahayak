from collections.abc import Mapping
from decimal import Decimal

from nyaya.config import get_settings
from nyaya.models import ModelPrice, TokenUsage, UsageRecord


class UnpricedModelError(ValueError):
    pass


def cost_inr(
    usage: TokenUsage,
    model: str,
    prices: Mapping[str, ModelPrice] | None = None,
) -> Decimal:
    price_table = get_settings().model_prices_inr if prices is None else prices
    if model not in price_table:
        raise UnpricedModelError(f"Configure MODEL_PRICES_INR for model {model}")
    price = price_table[model]
    return (
        usage.prompt_tokens * price.input_inr_per_million
        + usage.completion_tokens * price.output_inr_per_million
    ) / Decimal(1_000_000)


def total_cost_inr(
    records: list[UsageRecord], prices: Mapping[str, ModelPrice] | None = None
) -> Decimal:
    return sum((cost_inr(row.usage, row.model, prices) for row in records), start=Decimal(0))
