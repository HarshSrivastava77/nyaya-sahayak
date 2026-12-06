import argparse
from pathlib import Path

from nyaya.config import get_settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder
from nyaya.evaluation.results import atomic_write
from nyaya.ingest.index import get_client, index_chunks
from nyaya.models import Chunk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    text = args.fixture.read_text(encoding="utf-8")
    chunks = [Chunk.model_validate_json(line) for line in text.splitlines()]
    settings = get_settings()
    client = get_client(settings)
    dense = DenseEmbedder(settings)
    try:
        index_chunks(chunks, client, dense, SparseEmbedder(settings), settings)
        atomic_write(Path("data/chunks.jsonl"), text)
    finally:
        dense.close()
        client.close()


if __name__ == "__main__":
    main()
