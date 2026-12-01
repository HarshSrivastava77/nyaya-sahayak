from pathlib import Path

import pymupdf
import pytest

from nyaya.ingest.parse import _normalize, parse_pdf


def _write_pdf(path: Path, bodies: list[str], headers: list[str]) -> None:
    with pymupdf.open() as document:
        for number, (body, header) in enumerate(zip(bodies, headers, strict=True), start=1):
            page = document.new_page()
            page.insert_text((60, 25), header)
            page.insert_text((60, 110), body)
            page.insert_text((60, 820), f"Page {number} of {len(bodies)}")
        document.save(path)


def test_repeated_edges_are_removed_without_deleting_body_text(tmp_path: Path) -> None:
    path = tmp_path / "statute.pdf"
    _write_pdf(
        path,
        ["1. First section.\nRepeated heading\n(1) A duty.", "2. Second.\nExplanation. A reason."]
        + ["3. Third.\nRepeated heading"],
        ["Repeated heading"] * 3,
    )
    pages = parse_pdf(path)
    assert [page.page_no for page in pages] == [1, 2, 3]
    assert pages[0].text == "1. First section.\nRepeated heading\n(1) A duty."
    assert pages[1].text == "2. Second.\nExplanation. A reason."
    assert pages[2].text == "3. Third.\nRepeated heading"


def test_repetition_must_exceed_half_of_pages(tmp_path: Path) -> None:
    path = tmp_path / "threshold.pdf"
    _write_pdf(path, ["Body"] * 4, ["One-off", "Half", "Half", "Other"])
    pages = parse_pdf(path)
    assert pages[0].text.startswith("One-off\n")
    assert pages[1].text.startswith("Half\n")


def test_changing_page_numbers_in_repeated_headers(tmp_path: Path) -> None:
    path = tmp_path / "numbered.pdf"
    _write_pdf(path, ["Body"] * 3, [f"Gazette {number}" for number in range(1, 4)])
    assert [page.text for page in parse_pdf(path)] == ["Body"] * 3


def test_unicode_and_horizontal_whitespace_are_normalized() -> None:
    assert _normalize("  \ufb01ne\u00a0\t\uff11\uff12  ") == "fine 12"


def test_single_page_title_is_not_a_repeated_header(tmp_path: Path) -> None:
    path = tmp_path / "single.pdf"
    _write_pdf(path, ["Section text"], ["Act title"])
    assert parse_pdf(path)[0].text == "Act title\nSection text"


def test_blank_pages_retain_original_page_numbers(tmp_path: Path) -> None:
    path = tmp_path / "blank-page.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.new_page().insert_text((60, 110), "Section text")
        document.save(path)
    pages = parse_pdf(path)
    assert [(page.page_no, page.text) for page in pages] == [(1, ""), (2, "Section text")]


def test_pdf_without_text_requests_ocr(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(path)
    with pytest.raises(ValueError, match="OCR"):
        parse_pdf(path)
