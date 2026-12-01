from pathlib import Path

import pytest
from pydantic import ValidationError

from nyaya.evaluation.dataset import GoldItem, check_mapping_labels, load_gold, load_mapping

ROOT = Path(__file__).resolve().parents[1]


def test_repository_gold_and_mapping_labels() -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")
    mappings = load_mapping(ROOT / "data/ipc_bns_mapping.csv")
    check_mapping_labels(rows, mappings)
    assert len(rows) == 100
    assert len({m.old_section for m in mappings}) == 50
    assert {m.new_section for m in mappings if m.old_section == "498A"} == {"85", "86"}
    assert {m.new_section for m in mappings if m.old_section == "506"} == {"351(2)", "351(3)"}


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_act": ""},
        {"expected_sections": ["4", "4"]},
        {"expected_sections": ["4(1)"]},
        {"expected_sections": ["999"]},
        {"evidence": []},
        {"category": "multi_section"},
        {"ipc_section": "420"},
        {"reference_answer": "An answer without its required citation."},
    ],
)
def test_invalid_in_scope_labels_rejected(changes: dict[str, object]) -> None:
    payload = load_gold(ROOT / "eval/gold.jsonl")[0].model_dump()
    with pytest.raises(ValidationError):
        GoldItem.model_validate(payload | changes)


def test_out_of_scope_cannot_silently_become_answerable() -> None:
    row = load_gold(ROOT / "eval/gold.jsonl")[-1]
    with pytest.raises(ValidationError):
        GoldItem.model_validate(row.model_dump() | {"expected_sections": ["1"]})
    with pytest.raises(ValidationError):
        GoldItem.model_validate(row.model_dump() | {"reference_answer": "A guessed answer."})


def test_gold_rejects_duplicates_and_incomplete_full_set(tmp_path: Path) -> None:
    row = load_gold(ROOT / "eval/gold.jsonl")[0]
    path = tmp_path / "gold.jsonl"
    path.write_text(row.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="category counts"):
        load_gold(path)
    assert len(load_gold(path, require_full=False)) == 1
    path.write_text((row.model_dump_json() + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="unique IDs"):
        load_gold(path, require_full=False)


def test_ipc_wrong_parent_section_rejected() -> None:
    rows = load_gold(ROOT / "eval/gold.jsonl")
    mappings = load_mapping(ROOT / "data/ipc_bns_mapping.csv")
    altered = [m for m in mappings if m.old_section != "498A" or m.new_section != "86"]
    with pytest.raises(ValueError, match="correspondence"):
        check_mapping_labels(rows, altered)


def test_duplicate_correspondence_pair_rejected(tmp_path: Path) -> None:
    path = tmp_path / "mapping.csv"
    path.write_text(
        "old_code,old_section,new_code,new_section,title\n"
        "IPC,420,BNS,318(4),Cheating\n"
        "IPC,420,BNS,318(4),Cheating\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique IPC/BNS pairs"):
        load_mapping(path)
