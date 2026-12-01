import json
import runpy
import sys
from pathlib import Path
from uuid import UUID

import pytest
import tiktoken
import yaml
from pydantic import ValidationError

from nyaya.ingest.chunk import ActMeta, chunk_act
from nyaya.ingest.parse import Page, TextLine


@pytest.fixture
def encoding(monkeypatch: pytest.MonkeyPatch) -> tiktoken.Encoding:
    offline = tiktoken.Encoding(
        name="test_bytes",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([value]): value for value in range(256)},
        special_tokens={},
    )
    monkeypatch.setattr("nyaya.ingest.chunk.tiktoken.get_encoding", lambda _: offline)
    return offline


@pytest.fixture
def meta() -> ActMeta:
    return ActMeta(
        file="act.pdf",
        act="Test Act",
        year=2023,
        source_url="https://example.org/act.pdf",
        version="original_enactment",
    )


def test_three_sections_preserve_explanations_and_chapters(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    pages = [
        Page(
            page_no=1,
            text="CHAPTER I\nPRELIMINARY\n1. First.\n(1) Duty.\nExplanation 1.—Reason.\n"
            "Illustrations.\n(a) Example.\n2. Second.—Another duty.",
        ),
        Page(page_no=2, text="(2) Continuation.\nCHAPTER II\nPOWERS\n3. Third. Last duty."),
    ]
    chunks = chunk_act(pages, meta)
    assert [chunk.section_no for chunk in chunks] == ["1", "2", "3"]
    assert [chunk.chapter for chunk in chunks] == ["I", "I", "II"]
    assert [chunk.section_title for chunk in chunks] == ["First", "Second", "Third"]
    assert "Explanation 1.—Reason.\nIllustrations.\n(a) Example." in chunks[0].text
    assert "(2) Continuation." in chunks[1].text
    assert chunks[2].page_start == 2
    assert all(UUID(chunk.id).version == 5 for chunk in chunks)
    assert chunk_act(pages, meta) == chunks


def test_margin_heading_is_attached_and_removed_from_body(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    lines = [
        TextLine(text="Cheating by", bbox=(486, 101, 530, 110)),
        TextLine(text="personation.", bbox=(486, 111, 530, 120)),
        TextLine(
            text="319. (1) A person cheats by pretending to be another person.",
            bbox=(140, 100, 477, 112),
        ),
        TextLine(
            text="Explanation.—An example remains with the section.", bbox=(117, 140, 477, 152)
        ),
    ]
    page = Page(page_no=7, text="\n".join(line.text for line in lines), lines=lines)
    chunk = chunk_act([page], meta)[0]
    assert chunk.section_title == "Cheating by personation"
    assert chunk.text.count("Cheating by personation") == 1
    assert "(1) A person cheats" in chunk.text
    assert chunk.page_start == 7


def test_subsection_overlap_and_header_inclusive_limit(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    units = [f"({number}) " + chr(64 + number) * 130 for number in range(1, 5)]
    page = Page(page_no=1, text="1. Long.\n" + "\n".join(units))
    chunks = chunk_act([page], meta, max_tokens=350)
    assert len(chunks) == 3
    assert units[1] in chunks[0].text and units[1] in chunks[1].text
    assert units[2] in chunks[1].text and units[2] in chunks[2].text
    assert all(len(encoding.encode(chunk.text)) <= 350 for chunk in chunks)
    assert {chunk.section_no for chunk in chunks} == {"1"}


def test_single_oversized_subsection_preserves_all_unicode_text(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    body = "(1) " + "duty café " * 100
    chunks = chunk_act([Page(page_no=1, text="1. Long.\n" + body)], meta, max_tokens=150)
    assert len(chunks) > 1
    assert "".join(chunk.text.split("\n", 1)[1] for chunk in chunks) == body.strip()
    assert all(len(encoding.encode(chunk.text)) <= 150 for chunk in chunks)


def test_split_parts_keep_their_pdf_page(meta: ActMeta, encoding: tiktoken.Encoding) -> None:
    pages = [
        Page(page_no=5, text="1. Long.\n(1) " + "A" * 200),
        Page(page_no=6, text="(2) " + "B" * 200),
    ]
    chunks = chunk_act(pages, meta, max_tokens=260)
    assert [chunk.page_start for chunk in chunks] == [5, 6]


def test_circular_fallback_keeps_decimal_paragraph_numbers(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    circular = meta.model_copy(update={"kind": "circular"})
    pages = [Page(page_no=1, text="1. Banks shall comply.\n2.1 Banks must retain records.")]
    chunks = chunk_act(pages, circular)
    assert [chunk.section_no for chunk in chunks] == ["1", "2.1"]
    assert chunks[1].section_title == "Paragraph 2.1"
    assert "Banks must retain records." in chunks[1].text


@pytest.mark.parametrize(
    "text, message",
    [
        ("No sections here", "No numbered"),
        ("1. (1) Text without a title", "Missing section title"),
        ("1. First. Duty.\n1. Duplicate. Duty.", "Duplicate"),
    ],
)
def test_unrecognized_layout_fails_explicitly(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
    text: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        chunk_act([Page(page_no=1, text=text)], meta)


@pytest.mark.parametrize("filename", ["../act.pdf", "C:\\act.pdf", "act.txt"])
def test_manifest_rejects_paths_outside_raw_directory(meta: ActMeta, filename: str) -> None:
    with pytest.raises(ValidationError):
        ActMeta.model_validate({**meta.model_dump(), "file": filename})


def test_header_must_leave_room_for_text(meta: ActMeta, encoding: tiktoken.Encoding) -> None:
    with pytest.raises(ValueError, match="header exceeds"):
        chunk_act([Page(page_no=1, text="1. First. Duty.")], meta, max_tokens=10)


def test_section_number_does_not_require_a_following_space(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    chunks = chunk_act([Page(page_no=1, text="104.Title.—Body of section.")], meta)
    assert chunks[0].section_no == "104"
    assert chunks[0].section_title == "Title"


def test_expected_coverage_detects_a_missing_section(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    expected = meta.model_copy(update={"expected_sections": 3})
    with pytest.raises(ValueError, match="missing.*2"):
        chunk_act([Page(page_no=1, text="1. First. Duty.\n3. Third. Duty.")], expected)


def test_wide_left_margin_title_is_retained(meta: ActMeta, encoding: tiktoken.Encoding) -> None:
    lines = [
        TextLine(text="A long title", bbox=(57, 102, 116, 111)),
        TextLine(
            text="23.(1) Nothing is an offence under the following conditions.",
            bbox=(141, 100, 477, 112),
        ),
        TextLine(text="A body continuation must remain attached.", bbox=(117, 115, 477, 127)),
    ]
    chunk = chunk_act([Page(page_no=1, text="", lines=lines)], meta)[0]
    assert chunk.section_title == "A long title"
    assert chunk.section_no == "23"


def test_section_without_body_fails(meta: ActMeta, encoding: tiktoken.Encoding) -> None:
    with pytest.raises(ValueError, match="no body"):
        chunk_act([Page(page_no=1, text="1. Empty.")], meta)


def test_marginal_act_reference_does_not_replace_the_title(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    lines = [
        TextLine(text="68 of 1986.", bbox=(58, 100, 100, 109)),
        TextLine(text="Repeal and", bbox=(487, 102, 525, 111)),
        TextLine(text="savings.", bbox=(487, 112, 515, 121)),
        TextLine(text="107. (1) The previous Act is hereby repealed.", bbox=(141, 100, 477, 112)),
    ]
    chunk = chunk_act([Page(page_no=39, text="", lines=lines)], meta)[0]
    assert chunk.section_title == "Repeal and savings"


def test_publication_notice_is_excluded_without_losing_final_provision(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    page = Page(
        page_no=1,
        text="1. Repeal. Final provision.\n[PART II—SEC. 1]\n"
        "————\nSecretary signature\nUPLOADED BY THE MANAGER, GOVERNMENT PRESS\n"
        "Digitally signed by a publisher",
    )
    chunk = chunk_act([page], meta)[0]
    assert chunk.text.endswith("Final provision.")
    assert "Secretary" not in chunk.text
    assert "PART II" not in chunk.text


def test_repeated_text_split_has_correct_page_offsets(
    meta: ActMeta,
    encoding: tiktoken.Encoding,
) -> None:
    pages = [
        Page(page_no=1, text="1. Long.\n(1) " + "repeated " * 30),
        Page(page_no=2, text="repeated " * 30),
    ]
    chunks = chunk_act(pages, meta, max_tokens=130)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_start == 2
    assert all(len(encoding.encode(chunk.text)) <= 130 for chunk in chunks)


def test_dry_run_writes_validated_jsonl_for_every_manifest_file(
    tmp_path: Path,
    meta: ActMeta,
    encoding: tiktoken.Encoding,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "manifest.yaml"
    entries = [
        meta.model_dump(mode="json"),
        {
            **meta.model_dump(mode="json"),
            "file": "other.pdf",
            "act": "Other Act",
        },
    ]
    manifest.write_text(yaml.safe_dump(entries), encoding="utf-8")
    output = tmp_path / "chunks.jsonl"
    calls: list[str] = []

    def parse_fixture(path: Path) -> list[Page]:
        calls.append(path.name)
        return [Page(page_no=1, text="1. First. First duty.\n2. Second. Second duty.")]

    monkeypatch.setattr("nyaya.ingest.parse.parse_pdf", parse_fixture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ingest.py",
            "--dry-run",
            "--manifest",
            str(manifest),
            "--raw-dir",
            str(tmp_path),
            "--output",
            str(output),
        ],
    )
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/ingest.py"), run_name="__main__"
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert calls == ["act.pdf", "other.pdf"]
    assert len(rows) == 4
    assert {row["act"] for row in rows} == {"Test Act", "Other Act"}
    assert len({row["id"] for row in rows}) == 4
    assert "no provider calls" in capsys.readouterr().out
    assert not output.with_suffix(".jsonl.tmp").exists()
