import random
from pathlib import Path

from nyaya.evaluation.dataset import load_gold
from nyaya.evaluation.results import atomic_write
from nyaya.models import Chunk


def main() -> None:
    rows = [row for row in load_gold(Path("eval/gold.jsonl")) if row.type == "in_scope"]
    random.Random(42).shuffle(rows)
    selected = rows[:15]
    labels = {(row.expected_act, section) for row in selected for section in row.expected_sections}
    chunks = [
        Chunk.model_validate_json(line)
        for line in Path("data/chunks.jsonl")
        .read_text(
            encoding="utf-8",
        )
        .splitlines()
    ]
    fixture = [chunk for chunk in chunks if (chunk.act, chunk.section_no) in labels]
    if {(chunk.act, chunk.section_no) for chunk in fixture} != labels:
        raise ValueError("Smoke fixture is missing source sections")
    atomic_write(
        Path("eval/smoke_gold.jsonl"),
        "".join(row.model_dump_json() + "\n" for row in selected),
    )
    atomic_write(
        Path("tests/fixtures/ci_chunks.jsonl"),
        "".join(chunk.model_dump_json() + "\n" for chunk in fixture),
    )


if __name__ == "__main__":
    main()
