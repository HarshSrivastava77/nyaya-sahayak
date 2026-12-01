import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client import models

from nyaya.config import Settings
from nyaya.ingest.index import create_collection, index_chunks
from nyaya.models import Chunk


@pytest.fixture
def config() -> Settings:
    return Settings(_env_file=None, embed_batch_size=2)


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(
            id=str(uuid5(NAMESPACE_URL, f"Test Act:2023:original:{number}:0")),
            act="Test Act",
            year=2023,
            chapter="I",
            section_no=str(number),
            section_title="Duty",
            text=f"Test Act, Section {number}: Duty\nBody.",
            source_url="https://example.org/act.pdf",
            page_start=number,
        )
        for number in range(1, 4)
    ]


def _embedders() -> tuple[MagicMock, MagicMock]:
    dense, sparse = MagicMock(), MagicMock()
    dense.size = 3
    dense.embed.side_effect = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    sparse.embed.side_effect = lambda texts: [
        models.SparseVector(indices=[1, 2], values=[0.5, 0.2]) for _ in texts
    ]
    return dense, sparse


def test_collection_named_vectors_idf_and_keyword_indexes(config: Settings) -> None:
    client = MagicMock()
    client.collection_exists.return_value = False
    create_collection(client, 3, config)
    args = client.create_collection.call_args.kwargs
    assert args["vectors_config"]["dense"].size == 3
    assert args["vectors_config"]["dense"].distance == models.Distance.COSINE
    assert args["sparse_vectors_config"]["sparse"].modifier == models.Modifier.IDF
    assert args["metadata"]["dense_model"] == config.embed_model
    assert {call.kwargs["field_name"] for call in client.create_payload_index.call_args_list} == {
        "act",
        "section_no",
    }


def test_batch_upserts_preserve_ids_vectors_and_metadata(
    config: Settings,
    chunks: list[Chunk],
) -> None:
    client = MagicMock()
    client.collection_exists.return_value = False
    dense, sparse = _embedders()
    assert index_chunks(chunks, client, dense, sparse, config) == 3
    assert client.upsert.call_count == 2
    first = client.upsert.call_args_list[0].kwargs["points"][0]
    assert first.id == chunks[0].id
    assert first.payload == chunks[0].model_dump(mode="json")
    assert set(first.vector) == {"dense", "sparse"}
    assert client.upsert.call_args.kwargs["wait"] is True
    original_ids = [
        point.id for call in client.upsert.call_args_list for point in call.kwargs["points"]
    ]
    client.upsert.reset_mock()
    index_chunks(chunks, client, dense, sparse, config)
    assert original_ids == [
        point.id for call in client.upsert.call_args_list for point in call.kwargs["points"]
    ]


@pytest.mark.parametrize("difference", ["size", "model", "distance", "idf", "none"])
def test_existing_collection_is_checked_without_deleting_data(
    config: Settings,
    difference: str,
) -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    identity = {"dense_model": config.embed_model, "sparse_model": "Qdrant/bm25"}
    if difference == "model":
        identity["dense_model"] = "another-model-with-the-same-dimension"
    distance = models.Distance.DOT if difference == "distance" else models.Distance.COSINE
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={
                    "dense": models.VectorParams(
                        size=4 if difference == "size" else 3,
                        distance=distance,
                    )
                },
                sparse_vectors={
                    "sparse": models.SparseVectorParams(
                        modifier=None if difference == "idf" else models.Modifier.IDF,
                    )
                },
            ),
            metadata=identity,
        )
    )
    if difference == "none":
        create_collection(client, 3, config)
    else:
        with pytest.raises(ValueError, match="configuration differs"):
            create_collection(client, 3, config)
    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()


def test_duplicate_ids_fail_before_embedding(config: Settings, chunks: list[Chunk]) -> None:
    client = MagicMock()
    dense, sparse = _embedders()
    with pytest.raises(ValueError, match="Duplicate"):
        index_chunks([chunks[0], chunks[0]], client, dense, sparse, config)
    client.collection_exists.assert_not_called()
    dense.embed.assert_not_called()


def test_empty_corpus_cannot_create_collection(config: Settings) -> None:
    client = MagicMock()
    dense, sparse = _embedders()
    with pytest.raises(ValueError, match="empty"):
        index_chunks([], client, dense, sparse, config)
    client.create_collection.assert_not_called()


@pytest.mark.parametrize("fails", [False, True])
def test_full_ingest_closes_resources_on_success_and_failure(
    tmp_path: Path,
    config: Settings,
    chunks: list[Chunk],
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        json.dumps(
            [
                {
                    "file": "act.pdf",
                    "act": "Test Act",
                    "year": 2023,
                    "source_url": "https://example.org/act.pdf",
                    "version": "original_enactment",
                }
            ]
        ),
        encoding="utf-8",
    )
    client, dense, sparse = MagicMock(), MagicMock(), MagicMock()
    index = MagicMock(return_value=len(chunks))
    if fails:
        index.side_effect = ValueError("Index failed")
    monkeypatch.setattr("nyaya.config.get_settings", lambda: config)
    monkeypatch.setattr("nyaya.ingest.parse.parse_pdf", lambda path: [])
    monkeypatch.setattr("nyaya.ingest.chunk.chunk_act", lambda pages, meta: chunks)
    monkeypatch.setattr("nyaya.ingest.index.get_client", lambda settings: client)
    monkeypatch.setattr("nyaya.embeddings.DenseEmbedder", lambda settings: dense)
    monkeypatch.setattr("nyaya.embeddings.SparseEmbedder", lambda settings: sparse)
    monkeypatch.setattr("nyaya.ingest.index.index_chunks", index)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ingest.py",
            "--manifest",
            str(manifest),
            "--raw-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "chunks.jsonl"),
        ],
    )
    script = str(Path(__file__).resolve().parents[1] / "scripts/ingest.py")
    if fails:
        with pytest.raises(ValueError, match="Index failed"):
            runpy.run_path(script, run_name="__main__")
    else:
        runpy.run_path(script, run_name="__main__")
    dense.close.assert_called_once()
    client.close.assert_called_once()
