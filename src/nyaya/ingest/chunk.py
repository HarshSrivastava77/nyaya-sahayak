import logging
import re
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

import tiktoken
from pydantic import Field, HttpUrl, field_validator

from nyaya.ingest.parse import Page, TextLine
from nyaya.models import Chunk, DomainModel

logger = logging.getLogger(__name__)
_SECTION = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.+)$|^(\d+)\.(?!\d)\s*(.+)$")
_CHAPTER = re.compile(r"^CHAPTER\s*([IVXLCDM]+|\d+)\b", re.IGNORECASE)
_FURNITURE = re.compile(
    r"^(?:SEC\.\s*\d+\]|\[PART\s+[IVX]+(?:[—–-]\s*SEC\.\s*\d+\])?[—–-]?)$",
    re.IGNORECASE,
)
_ACT_REFERENCE = re.compile(r"^\d+\s+of\s+\d{4}\.?$", re.IGNORECASE)


class ActMeta(DomainModel):
    file: str = Field(min_length=1)
    act: str = Field(min_length=1)
    year: int = Field(ge=1800, le=2100)
    source_url: HttpUrl
    version: str = Field(min_length=1)
    kind: Literal["act", "circular"] = "act"
    expected_sections: int | None = Field(default=None, ge=1)

    @field_validator("file")
    @classmethod
    def local_pdf_name(cls, value: str) -> str:
        if Path(value).name != value or "/" in value or "\\" in value:
            raise ValueError("Manifest file must be a filename inside the raw directory")
        if not value.lower().endswith(".pdf"):
            raise ValueError("Manifest file must be a PDF")
        return value


class _Section(DomainModel):
    number: str
    title: str
    chapter: str
    lines: list[str] = Field(default_factory=list)
    line_pages: list[int] = Field(default_factory=list)


def _match_section(text: str) -> tuple[str, str] | None:
    match = _SECTION.match(text)
    if match:
        return (match[1], match[2]) if match[1] else (match[3], match[4])
    return None


def _page_body(page: Page) -> tuple[list[str], dict[str, str]]:
    if not page.lines:
        return page.text.splitlines(), {}
    broad = [line for line in page.lines if line.bbox[2] - line.bbox[0] > 250]
    if not broad:
        return page.text.splitlines(), {}
    left = min(line.bbox[0] for line in broad)
    right = median(line.bbox[2] for line in broad)
    side = [
        line
        for line in page.lines
        if (line.bbox[0] < left - 20 and line.bbox[2] < left + 5) or line.bbox[0] > right + 5
    ]
    body = [line for line in page.lines if line not in side]
    starts: list[tuple[TextLine, tuple[str, str]]] = []
    for line in body:
        match = _match_section(line.text)
        if match is not None:
            starts.append((line, match))
    titles: dict[str, str] = {}
    consumed: list[TextLine] = []
    for line, match in starts:
        candidates = [
            part
            for part in side
            if abs(part.bbox[1] - line.bbox[1]) <= 6 and not _ACT_REFERENCE.fullmatch(part.text)
        ]
        if not candidates:
            continue
        first = min(candidates, key=lambda part: abs(part.bbox[1] - line.bbox[1]))
        next_start = min(
            (other.bbox[1] for other, _ in starts if other.bbox[1] > line.bbox[1] + 6),
            default=float("inf"),
        )
        group = [first]
        for part in sorted(side, key=lambda part: part.bbox[1]):
            if (
                part.bbox[1] > group[-1].bbox[1]
                and part.bbox[1] - group[-1].bbox[1] <= 14
                and abs(part.bbox[0] - first.bbox[0]) < 8
                and part.bbox[1] < next_start - 3
                and not _ACT_REFERENCE.fullmatch(part.text)
            ):
                group.append(part)
        title = " ".join(part.text for part in group).rstrip(".")
        titles[match[0]] = re.sub(r"(?<=\w)-\s+(?=\w)", "-", title)
        consumed.extend(group)
    # Unmatched marginal references remain available as source text.
    return [line.text for line in page.lines if line not in consumed], titles


def _sections(pages: list[Page], *, paragraphs: bool = False) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None
    chapter = ""
    skip_chapter_title = False
    for page in pages:
        lines, titles = _page_body(page)
        if page is pages[-1] and any(line.startswith("UPLOADED BY THE MANAGER") for line in lines):
            publication = next(
                index
                for index, line in enumerate(lines)
                if line.startswith("UPLOADED BY THE MANAGER")
            )
            cutoff = max(
                (
                    index
                    for index, line in enumerate(lines[:publication])
                    if re.fullmatch(r"[—–─_-]{3,}", line)
                ),
                default=publication,
            )
            lines = lines[:cutoff]
        for text in lines:
            text = text.strip()
            if not text or _FURNITURE.fullmatch(text):
                continue
            heading = _CHAPTER.match(text)
            if heading:
                if current:
                    sections.append(current)
                    current = None
                chapter = heading[1]
                skip_chapter_title = True
                continue
            if skip_chapter_title and text.isupper() and not _match_section(text):
                continue
            skip_chapter_title = False
            start = _match_section(text)
            if start:
                if current:
                    sections.append(current)
                number, body = start
                title = titles.get(number)
                if title is None:
                    inline = re.match(r"^(.+?)(?:\.—|\.\s+|\.\s*$|—)(.*)$", body)
                    if paragraphs:
                        title = f"Paragraph {number}"
                    elif inline and not body.startswith("("):
                        title, body = inline[1].strip(), inline[2].strip()
                    else:
                        raise ValueError(
                            f"Missing section title for {number} on PDF page {page.page_no}"
                        )
                current = _Section(
                    number=number,
                    title=title,
                    chapter=chapter,
                    lines=[body] if body else [],
                    line_pages=[page.page_no] if body else [],
                )
            elif current:
                current.lines.append(text)
                current.line_pages.append(page.page_no)
    if current:
        sections.append(current)
    if not sections:
        raise ValueError("No numbered sections or paragraphs were found")
    numbers = [section.number for section in sections]
    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate section numbers detected; inspect the PDF layout")
    return sections


def _hard_split(text: str, header: str, limit: int, encoding: tiktoken.Encoding) -> list[str]:
    pieces: list[str] = []
    while text:
        low, high = 0, len(text)
        while low < high:
            midpoint = (low + high + 1) // 2
            if len(encoding.encode(header + text[:midpoint], disallowed_special=())) <= limit:
                low = midpoint
            else:
                high = midpoint - 1
        if low == 0:
            raise ValueError("Token limit leaves no room for section text after its header")
        end = low
        if low < len(text):
            boundary = text.rfind(" ", 0, low + 1)
            if boundary > low // 2:
                end = boundary
        while end and len(encoding.encode(header + text[:end], disallowed_special=())) > limit:
            end -= 1
        if not end:
            raise ValueError("Token limit leaves no room for section text after its header")
        pieces.append(text[:end])
        text = text[end:]
    return pieces


def _parts(
    section: _Section,
    header: str,
    limit: int,
    encoding: tiktoken.Encoding,
) -> list[tuple[int, str]]:
    body = "\n".join(section.lines).strip()
    if not body:
        raise ValueError(f"Section {section.number} contains no body text")

    def fits(text: str) -> bool:
        return len(encoding.encode(header + text, disallowed_special=())) <= limit

    if fits(body):
        return [(0, body)]
    boundaries = sorted({0, *(match.start() for match in re.finditer(r"(?m)^\(\d+\)", body))})
    units = [
        (start, body[start:end])
        for start, end in zip(boundaries, [*boundaries[1:], len(body)], strict=True)
    ]
    parts: list[tuple[int, str]] = []
    accumulated: list[tuple[int, str]] = []
    for offset, unit in units:
        if accumulated and not fits("".join(text for _, text in accumulated) + unit):
            parts.append((accumulated[0][0], "".join(text for _, text in accumulated)))
            overlap = accumulated[-1]
            accumulated = [overlap] if fits(overlap[1] + unit) else []
            if not accumulated:
                logger.warning("Section %s: overlap omitted to respect token limit", section.number)
        if not fits(unit):
            if accumulated:
                parts.append((accumulated[0][0], "".join(text for _, text in accumulated)))
                accumulated = []
            logger.warning("Section %s: oversized subsection split within its text", section.number)
            for piece in _hard_split(unit, header, limit, encoding):
                parts.append((offset, piece))
                offset += len(piece)
        else:
            accumulated.append((offset, unit))
    if accumulated:
        parts.append((accumulated[0][0], "".join(text for _, text in accumulated)))
    return parts


def chunk_act(pages: list[Page], meta: ActMeta, *, max_tokens: int = 800) -> list[Chunk]:
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    encoding = tiktoken.get_encoding("cl100k_base")
    chunks: list[Chunk] = []
    sections = _sections(pages, paragraphs=meta.kind == "circular")
    if meta.expected_sections is not None:
        expected = {str(number) for number in range(1, meta.expected_sections + 1)}
        actual = {section.number for section in sections}
        if actual != expected:
            raise ValueError(
                f"Section coverage mismatch: missing {sorted(expected - actual)}, "
                f"unexpected {sorted(actual - expected)}"
            )
    for section in sections:
        chapter = f", Chapter {section.chapter}" if section.chapter else ""
        header = f"{meta.act}{chapter}, Section {section.number}: {section.title}\n"
        if len(encoding.encode(header, disallowed_special=())) >= max_tokens:
            raise ValueError("Section header exceeds token budget")
        source_body = "\n".join(section.lines).strip()
        for part, (offset, body) in enumerate(_parts(section, header, max_tokens, encoding)):
            content_offset = offset + len(body) - len(body.lstrip())
            line_index = source_body[:content_offset].count("\n")
            page_start = section.line_pages[min(line_index, len(section.line_pages) - 1)]
            identity = f"{meta.act}:{meta.year}:{meta.version}:{section.number}:{part}"
            chunks.append(
                Chunk(
                    id=str(uuid5(NAMESPACE_URL, identity)),
                    act=meta.act,
                    year=meta.year,
                    chapter=section.chapter,
                    section_no=section.number,
                    section_title=section.title,
                    text=header + body,
                    source_url=meta.source_url,
                    page_start=page_start,
                )
            )
    return chunks
