import argparse
import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf
from pydantic import Field, TypeAdapter, model_validator

from nyaya.evaluation.dataset import Act, check_mapping_labels, load_gold, load_mapping
from nyaya.models import DomainModel

ROOT = Path(__file__).resolve().parents[1]


class CorpusSource(DomainModel):
    act: Act
    file: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pages: int = Field(ge=1)
    version: str

    @model_validator(mode="after")
    def safe_filename(self) -> "CorpusSource":
        if Path(self.file).name != self.file or "/" in self.file or "\\" in self.file:
            raise ValueError("Corpus file must be a filename")
        return self


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate gold labels without provider calls")
    parser.add_argument("--check-pdfs", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    rows = load_gold(ROOT / "eval/gold.jsonl")
    mappings = load_mapping(ROOT / "data/ipc_bns_mapping.csv")
    check_mapping_labels(rows, mappings)
    corpus = TypeAdapter(list[CorpusSource]).validate_json((ROOT / "eval/corpus.json").read_text())
    if len(corpus) != 2 or len({s.act for s in corpus}) != 2:
        raise ValueError("Expected exactly two distinct corpus Acts")
    if args.check_pdfs:
        pages: dict[str, list[str]] = {}
        for source in corpus:
            path = args.raw_dir / source.file
            if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
                raise ValueError(f"PDF fingerprint changed: {source.file}")
            with pymupdf.open(path) as document:
                if len(document) != source.pages:
                    raise ValueError(f"PDF page count changed: {source.file}")
                pages[source.act] = [normalize(page.get_text(sort=True)) for page in document]
        for row in rows:
            for evidence in row.evidence:
                original = pages[row.expected_act]
                if (
                    evidence.pdf_page > len(original)
                    or normalize(evidence.quote) not in original[evidence.pdf_page - 1]
                ):
                    raise ValueError(f"{row.id}: PDF anchor not found for {evidence.section_no}")
        print("Original PDF fingerprints and all source anchors passed.")
    print(f"Gold: {len(rows)} questions; categories: {dict(Counter(r.category for r in rows))}")
    print(f"Mapping: {len(mappings)} rows; {len({m.old_section for m in mappings})} IPC sections.")
    print("No provider calls were made. These checks do not measure answer quality.")


if __name__ == "__main__":
    main()
