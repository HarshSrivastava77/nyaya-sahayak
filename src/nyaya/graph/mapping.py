import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from nyaya.models import DomainModel


class Mapping(DomainModel):
    old_code: str
    old_section: str
    new_code: str
    new_section: str
    title: str


_TYPO_ALIASES = {
    "cheeting": "cheating",
    "harasment": "harassment",
    "kidnaping": "kidnapping",
    "murderd": "murder",
    "punishmant": "punishment",
    "punshment": "punishment",
    "provison": "provision",
    "stalkng": "stalking",
}

_INTENT_ALIASES = (
    (
        r"\b(?:trying|tries|tried|attempting|attempted|wants? to)\s+(?:to\s+)?"
        r"(?:kill|murder|finish off)\b",
        "attempt to murder",
    ),
    (
        r"\b(?:trying|tries|tried|attempting|attempted)\s+to\s+take\s+"
        r"(?:someone's|a person's|another person's)\s+life\b",
        "attempt to murder",
    ),
    (
        r"\b(?:killing|kills|killed|taking)\s+(?:someone's|a person's|another person's)\s+life\b",
        "murder",
    ),
    (
        r"\b(?:accidentally|negligently|carelessly)\s+(?:killed|caused the death of)\b",
        "causing death by negligence",
    ),
    (r"\b(?:fraud|deception|deceit|scammed|scam|tricked|cheated)\b", "cheating"),
    (
        r"\b(?:stole|steal|stealing|took|taking)\s+(?:my|someone's|another person's)?\s*property\b",
        "theft",
    ),
    (
        r"\b(?:stole|steal|stealing|took|taking)\s+(?:my\s+)?(?:phone|bag|chain|purse)\b",
        "snatching",
    ),
    (r"\b(?:took|take|taking)\s+(?:money|property)\s+by\s+(?:force|threat)\b", "robbery"),
    (r"\b(?:demanded|demanding|asked for)\s+(?:money|property)\s+by\s+threat\b", "extortion"),
    (
        r"\b(?:keeps? following|repeatedly follows?|follows? me everywhere|"
        r"being followed|tracking me)\b",
        "stalking",
    ),
    (
        r"\b(?:secretly records?|secretly watches?|secretly films?|films? without consent)\b",
        "voyeurism",
    ),
    (r"\b(?:unwanted sexual comments?|sexual remarks?|unwanted touching)\b", "sexual harassment"),
    (
        r"\b(?:threatens?|threatening|threatened)\s+(?:to\s+)?(?:hurt|kill|harm)\b",
        "criminal intimidation",
    ),
    (r"\b(?:threatens?|threatening|threatened)\s+(?:me|someone)\b", "criminal intimidation"),
    (r"\b(?:ruin|damage|destroy)\s+(?:my|someone's)\s+reputation\b", "defamation"),
    (
        r"\b(?:false accusation|false statement)\s+(?:about|against)\s+(?:me|someone)\b",
        "defamation",
    ),
    (r"\b(?:beat|beaten|hit|hits|injured|injure|bodily pain)\b", "hurt"),
    (r"\b(?:broken|fractured|fracture)\s+(?:bone|tooth|teeth)\b", "grievous hurt"),
    (r"\b(?:threw|throwing|thrown)\s+acid\b", "grievous hurt by use of acid"),
    (
        r"\b(?:entered|entering|goes? into)\s+(?:my|someone's)\s+"
        r"(?:house|property)\s+without permission\b",
        "criminal trespass",
    ),
    (
        r"\b(?:locked|locks?|held|holding)\s+(?:someone|me)\s+"
        r"(?:inside|against (?:my|their) will)\b",
        "wrongful confinement",
    ),
    (r"\b(?:forced|forcing|made)\s+(?:someone|me)\s+to\s+work\b", "unlawful compulsory labour"),
    (r"\b(?:damaged|destroyed|set fire to)\s+(?:my|someone's)\s+property\b", "mischief"),
    (r"\b(?:fake|forged|falsified)\s+(?:document|signature|certificate)\b", "forgery"),
    (r"\b(?:paid|offered|took|accepted)\s+(?:a\s+)?bribe\b", "bribery"),
    (r"\b(?:took|take|taking|carried)\s+(?:a\s+)?child\s+away\b", "kidnapping"),
    (
        r"\b(?:(?:bad|defective|faulty)\s+(?:product|goods)|(?:product|goods)\s+is\s+(?:bad|defective|faulty))\b",
        "product liability",
    ),
    (
        r"\b(?:false|misleading|deceptive)\s+(?:advertisement|advertising|ad)\b",
        "false or misleading advertisement",
    ),
    (
        r"\b(?:how long|time limit|deadline)\s+(?:to\s+)?(?:file|filing)\s+"
        r"(?:a\s+)?consumer complaint\b",
        "limitation period",
    ),
    (
        r"\b(?:file|filing|make)\s+(?:a\s+)?consumer complaint\b",
        "manner in which complaint shall be made",
    ),
    (
        r"\b(?:consumer|commission)\s+(?:appeal|appealing)\b",
        "appeal against order of District Commission",
    ),
    (r"\b(?:settle|settlement|resolve)\s+(?:a\s+)?consumer dispute\b", "mediation settlement"),
)


def normalize_legal_query(question: str) -> str:
    normalized = unicodedata.normalize("NFKC", question).casefold()
    normalized = normalized.replace("’", "'").replace("–", "-").replace("—", "-")
    normalized = " ".join(normalized.split())
    for typo, correction in _TYPO_ALIASES.items():
        normalized = re.sub(rf"\b{re.escape(typo)}\b", correction, normalized)
    expanded = normalized
    concepts: list[str] = []
    for pattern, replacement in _INTENT_ALIASES:
        if re.search(pattern, expanded):
            expanded = re.sub(pattern, replacement, expanded)
            concepts.append(replacement)
    if concepts:
        expanded = f"{expanded} {' '.join(dict.fromkeys(concepts))}"
    return " ".join(expanded.split())


def _expand_offence_phrasing(question: str) -> str:
    return normalize_legal_query(question)


@lru_cache(maxsize=8)
def _load_mappings(path: str, mtime_ns: int) -> tuple[Mapping, ...]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return tuple(Mapping.model_validate(row) for row in csv.DictReader(stream))


def load_mappings(path: Path) -> tuple[Mapping, ...]:
    return _load_mappings(str(path), path.stat().st_mtime_ns)


def rewrite_query(question: str, path: Path) -> tuple[str, list[str]]:
    patterns = (
        r"\bIPC\s*(?:section\s*)?(\d+[A-Za-z]?)\b",
        r"\b(?:section\s*)?(\d+[A-Za-z]?)\s*(?:of\s+(?:the\s+)?)?IPC\b",
    )
    sections = {
        match.upper() for pattern in patterns for match in re.findall(pattern, question, re.I)
    }
    notes: list[str] = []
    mappings = load_mappings(path)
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
    expanded = normalize_legal_query(question)
    expanded = re.sub(r"\bBNS\b", "Bharatiya Nyaya Sanhita", expanded, flags=re.I)
    expanded = re.sub(r"\bCPA\b", "Consumer Protection Act", expanded, flags=re.I)
    return " ".join([expanded, *notes]).strip(), notes
