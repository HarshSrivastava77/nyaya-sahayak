import csv
import re
from pathlib import Path

from nyaya.models import DomainModel


class Mapping(DomainModel):
    old_code: str
    old_section: str
    new_code: str
    new_section: str
    title: str


def _expand_offence_phrasing(question: str) -> str:
    aliases = (
        (r"\b(?:trying|tries|tried|attempting|attempted)\s+to\s+kill\b", "attempt to murder"),
        (
            r"\b(?:trying|tries|tried|attempting|attempted)\s+to\s+take\s+"
            r"(?:someone's|a person's)\s+life\b",
            "attempt to murder",
        ),
        (r"\b(?:killing|kills|killed|taking)\s+(?:someone's|a person's)\s+life\b", "murder"),
        (r"\b(?:fraud|deception|deceit)\b", "cheating"),
    )
    expanded = question.casefold()
    for pattern, replacement in aliases:
        expanded = re.sub(pattern, replacement, expanded)
    return expanded


def rewrite_query(question: str, path: Path) -> tuple[str, list[str]]:
    patterns = (
        r"\bIPC\s*(?:section\s*)?(\d+[A-Za-z]?)\b",
        r"\b(?:section\s*)?(\d+[A-Za-z]?)\s*(?:of\s+(?:the\s+)?)?IPC\b",
    )
    sections = {
        match.upper() for pattern in patterns for match in re.findall(pattern, question, re.I)
    }
    notes: list[str] = []
    with path.open(encoding="utf-8", newline="") as stream:
        mappings = [Mapping.model_validate(row) for row in csv.DictReader(stream)]
    if not sections and re.search(r"\b(?:IPC|Indian Penal Code)\b", question, re.I):
        lowered = _expand_offence_phrasing(question)
        stopwords = {"a", "an", "and", "definition", "for", "of", "punishment", "the", "to"}
        title_matches = [
            item
            for item in mappings
            if item.old_code == "IPC"
            and all(
                word in lowered
                for word in re.findall(r"[a-z]+", item.title.casefold())
                if word not in stopwords
            )
            and not ("attempt" in item.title.casefold() and "attempt" not in lowered)
        ]
        if "definition" not in lowered:
            candidates = [
                item for item in title_matches if "definition" not in item.title.casefold()
            ]
            if candidates:
                title_matches = candidates
        if "attempt" in lowered:
            candidates = [item for item in title_matches if "attempt" in item.title.casefold()]
            if candidates:
                title_matches = candidates
        elif len(title_matches) > 1 and "punishment" not in lowered:
            candidates = [item for item in title_matches if "punishment" in item.title.casefold()]
            if candidates:
                title_matches = candidates
        sections = {item.old_section.upper() for item in title_matches}
    if sections:
        notes = [
            f"IPC {item.old_section} maps to Bharatiya Nyaya Sanhita Section "
            f"{item.new_section}: {item.title}"
            for item in mappings
            if item.old_code == "IPC" and item.old_section.upper() in sections
        ]
    expanded = re.sub(r"\bBNS\b", "Bharatiya Nyaya Sanhita", question, flags=re.I)
    expanded = re.sub(r"\bCPA\b", "Consumer Protection Act", expanded, flags=re.I)
    return " ".join([expanded, *notes]).strip(), notes
