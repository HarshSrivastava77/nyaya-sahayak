import argparse
import logging
from pathlib import Path
from time import perf_counter

import yaml
from pydantic import TypeAdapter

from nyaya.ingest.chunk import ActMeta, chunk_act
from nyaya.ingest.parse import parse_pdf
from nyaya.models import Chunk


def main() -> None:
    started = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/chunks.jsonl"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    manifest = TypeAdapter(list[ActMeta]).validate_python(
        yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    )
    if not manifest or len({entry.file for entry in manifest}) != len(manifest):
        parser.error("Manifest must contain unique, nonempty PDF entries")
    chunks: list[Chunk] = []
    for entry in manifest:
        source = (args.raw_dir / entry.file).resolve()
        if not source.is_relative_to(args.raw_dir.resolve()):
            parser.error("PDF path must remain inside the raw directory")
        pages = parse_pdf(source)
        document_chunks = chunk_act(pages, entry)
        chunks.extend(document_chunks)
        sections = {chunk.section_no for chunk in document_chunks}
        print(
            f"{entry.file}: {len(pages)} pages, "
            f"{len(sections)} sections, {len(document_chunks)} chunks"
        )
        for index in sorted({0, len(document_chunks) // 2, len(document_chunks) - 1}):
            sample = document_chunks[index]
            print(f"  Sample: section {sample.section_no}, PDF page {sample.page_start}")
            print(sample.text)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in chunks), encoding="utf-8"
    )
    temporary.replace(args.output)
    if args.dry_run:
        print(f"Wrote {len(chunks)} chunks to {args.output}; no provider calls were made.")
    else:
        print("Preparing embedding models and the local index...", flush=True)
        from nyaya.config import get_settings
        from nyaya.embeddings import DenseEmbedder, SparseEmbedder
        from nyaya.ingest.index import get_client, index_chunks

        settings = get_settings()
        client = get_client(settings)
        dense: DenseEmbedder | None = None
        try:
            dense = DenseEmbedder(settings)
            sparse = SparseEmbedder(settings)
            print(f"Indexing {len(chunks)} chunks with {settings.embed_model}...", flush=True)
            count = index_chunks(chunks, client, dense, sparse, settings)
            print(f"Indexed {count} chunks into {settings.qdrant_collection}.")
        finally:
            if dense is not None:
                dense.close()
            client.close()
    print(f"Elapsed: {perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    main()
