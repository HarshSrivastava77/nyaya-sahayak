import argparse
import math
from pathlib import Path

from nyaya.evaluation.results import RunResult


def check(result: RunResult, expected: int = 15) -> None:
    if (
        result.in_scope_count != expected
        or result.out_of_scope_count != 0
        or result.summary.get("retrieval_completed") != expected
        or result.summary.get("answers_completed") != expected
        or result.summary.get("ragas_completed") != expected
    ):
        raise ValueError("Evaluation gate requires complete coverage of the smoke set")
    for metric in ("faithfulness", "hit_at_5"):
        value = result.summary.get(metric)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0.8:
            raise ValueError(f"Evaluation gate failed: {metric} must be at least 0.80")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    check(RunResult.model_validate_json(args.result.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
