import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf
from pydantic import Field

from nyaya.models import DomainModel

logger = logging.getLogger(__name__)
_PAGE_NUMBER = re.compile(r"(?:page\s+)?\d+(?:\s+(?:of|/)\s+\d+)?", re.IGNORECASE)


class TextLine(DomainModel):
    text: str
    bbox: tuple[float, float, float, float]


class Page(DomainModel):
    text: str
    page_no: int = Field(ge=1)
    lines: list[TextLine] = Field(default_factory=list)


class _Line(TextLine):
    edge: bool


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _edge_key(text: str) -> str:
    return re.sub(r"\b\d+\b", "#", text).casefold()


def parse_pdf(path: str | Path) -> list[Page]:
    pages: list[list[_Line]] = []
    with pymupdf.open(path) as document:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs must be unlocked before ingestion")
        for page in document:
            margin = min(90.0, page.rect.height * 0.10)
            lines: list[_Line] = []
            for block in page.get_text("dict", sort=True)["blocks"]:
                for line in block.get("lines", []):
                    text = _normalize("".join(span["text"] for span in line["spans"]))
                    if text:
                        top, bottom = line["bbox"][1], line["bbox"][3]
                        lines.append(
                            _Line(
                                text=text,
                                bbox=tuple(line["bbox"]),
                                edge=bottom <= page.rect.y0 + margin
                                or top >= page.rect.y1 - margin,
                            )
                        )
            pages.append(lines)

    frequencies = Counter(
        key for lines in pages for key in {_edge_key(line.text) for line in lines if line.edge}
    )
    repeated = {key for key, count in frequencies.items() if count >= 2 and count > len(pages) / 2}
    result: list[Page] = []
    for number, lines in enumerate(pages, start=1):
        retained = [
            TextLine(text=line.text, bbox=line.bbox)
            for line in lines
            if not (
                line.edge
                and (
                    _edge_key(line.text) in repeated
                    or _PAGE_NUMBER.fullmatch(line.text.strip(" -–—"))
                    or re.fullmatch(r"[_─—-]{3,}", line.text)
                )
            )
        ]
        result.append(
            Page(page_no=number, text="\n".join(line.text for line in retained), lines=retained)
        )
    if not any(page.text for page in result):
        raise ValueError("PDF has no extractable text; OCR is required for scanned documents")
    logger.info("Parsed PDF", extra={"file": str(path), "pages": len(result)})
    return result
