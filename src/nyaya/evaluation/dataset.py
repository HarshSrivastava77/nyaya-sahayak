import csv
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from nyaya.graph.prompts import REFUSAL_ANSWERS
from nyaya.models import DomainModel

Act = Literal["Bharatiya Nyaya Sanhita", "Consumer Protection Act"]
Category = Literal["direct", "ipc_bns", "multi_section", "out_of_scope"]
EXPECTED_COUNTS = {"direct": 60, "ipc_bns": 15, "multi_section": 10, "out_of_scope": 15}


class SourceEvidence(DomainModel):
    section_no: str = Field(pattern=r"^[1-9]\d*$")
    pdf_page: int = Field(ge=1)
    quote: str = Field(min_length=3)


class GoldItem(DomainModel):
    id: str = Field(pattern=r"^[dmxo]\d{2}$")
    question: str = Field(min_length=10, max_length=4000)
    reference_answer: str = Field(min_length=10)
    expected_act: Literal["", "Bharatiya Nyaya Sanhita", "Consumer Protection Act"]
    expected_sections: list[str]
    type: Literal["in_scope", "out_of_scope"]
    category: Category
    evidence: list[SourceEvidence]
    ipc_section: str | None = Field(default=None, pattern=r"^[1-9]\d*[A-Z]{0,2}$")
    scope_reason: str | None = None

    @model_validator(mode="after")
    def check_labels(self) -> "GoldItem":
        if self.type == "out_of_scope":
            if (
                self.category != "out_of_scope"
                or self.expected_act
                or self.expected_sections
                or self.evidence
                or self.ipc_section
                or not self.scope_reason
                or self.reference_answer not in REFUSAL_ANSWERS
            ):
                raise ValueError("Out-of-scope rows need the exact refusal and a scope reason only")
            return self
        if self.category == "out_of_scope" or not self.expected_act or not self.expected_sections:
            raise ValueError("In-scope rows need an Act and section labels")
        if self.scope_reason is not None:
            raise ValueError("Only out-of-scope rows have a scope reason")
        sections = set(self.expected_sections)
        if len(sections) != len(self.expected_sections) or any(
            re.fullmatch(r"[1-9]\d*", section) is None for section in sections
        ):
            raise ValueError("Expected sections must be unique parent-section numbers")
        if {e.section_no for e in self.evidence} != sections:
            raise ValueError("Every expected section needs PDF evidence")
        if self.category == "direct" and len(sections) != 1:
            raise ValueError("Direct questions need exactly one section")
        if self.category == "multi_section" and len(sections) < 2:
            raise ValueError("Multi-section questions need at least two sections")
        if (self.category == "ipc_bns") != (self.ipc_section is not None):
            raise ValueError("Only IPC/BNS questions need an IPC section")
        if self.category == "ipc_bns" and self.expected_act != "Bharatiya Nyaya Sanhita":
            raise ValueError("IPC correspondence labels must reference BNS")
        for section in sections:
            if f"[{self.expected_act}, Section {section}]" not in self.reference_answer:
                raise ValueError("Reference answer must cite every expected section")
        return self


class IpcMapping(DomainModel):
    old_code: Literal["IPC"]
    old_section: str = Field(pattern=r"^[1-9]\d*[A-Z]{0,2}$")
    new_code: Literal["BNS"]
    new_section: str = Field(pattern=r"^[1-9]\d*(?:\(\d+\))*$")
    title: str = Field(min_length=1)


def load_gold(path: Path, *, require_full: bool = True) -> list[GoldItem]:
    rows = [
        GoldItem.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("Gold set must be nonempty with unique IDs")
    questions = {" ".join(row.question.casefold().split()) for row in rows}
    if len(questions) != len(rows):
        raise ValueError("Gold questions must be unique")
    if require_full and Counter(row.category for row in rows) != EXPECTED_COUNTS:
        raise ValueError(f"Gold category counts must be {EXPECTED_COUNTS}")
    return rows


def load_mapping(path: Path) -> list[IpcMapping]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [IpcMapping.model_validate(row) for row in csv.DictReader(stream)]
    if not rows or len({(r.old_section, r.new_section) for r in rows}) != len(rows):
        raise ValueError("Mapping must be nonempty with unique IPC/BNS pairs")
    return rows


def check_mapping_labels(rows: list[GoldItem], mappings: list[IpcMapping]) -> None:
    for row in rows:
        if row.category == "ipc_bns":
            expected = {
                m.new_section.partition("(")[0]
                for m in mappings
                if m.old_section == row.ipc_section
            }
            if expected != set(row.expected_sections):
                raise ValueError(f"{row.id}: IPC correspondence and expected BNS sections disagree")
