from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import models

from nyaya.config import Settings
from nyaya.models import Chunk
from nyaya.retrieval.hybrid import IndexNotReadyError, dense_search


def _client(config: Settings, chunks: list[Chunk]) -> tuple[MagicMock, MagicMock]:
    client, embedder = MagicMock(), MagicMock()
    embedder.size = 3
    embedder.embed.return_value = [[0.1, 0.2, 0.3]]
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={
                    "dense": models.VectorParams(size=3, distance=models.Distance.COSINE),
                }
            ),
            metadata={"dense_model": config.embed_model},
        )
    )
    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(id=chunk.id, payload=chunk.model_dump(mode="json")) for chunk in chunks
        ]
    )
    return client, embedder


def test_baseline_search_uses_only_the_dense_vector(sample_sources: list[Chunk]) -> None:
    config = Settings(_env_file=None)
    client, embedder = _client(config, sample_sources)
    result = dense_search("Question", client=client, embedder=embedder, settings=config)
    assert result == sample_sources
    args = client.query_points.call_args.kwargs
    assert args["using"] == "dense"
    assert args["limit"] == 5
    assert "prefetch" not in args
    embedder.embed.assert_called_once_with(["Question"], query=True)
    client.close.assert_not_called()


def test_retrieval_rejects_different_model_with_the_same_dimension(
    sample_sources: list[Chunk],
) -> None:
    config = Settings(_env_file=None)
    client, embedder = _client(config, sample_sources)
    client.get_collection.return_value.config.metadata["dense_model"] = "different"
    with pytest.raises(IndexNotReadyError, match="does not match"):
        dense_search("Question", client=client, embedder=embedder, settings=config)
    client.query_points.assert_not_called()


def test_invalid_source_metadata_is_not_passed_to_generation(sample_sources: list[Chunk]) -> None:
    config = Settings(_env_file=None)
    client, embedder = _client(config, sample_sources)
    del client.query_points.return_value.points[0].payload["source_url"]
    with pytest.raises(IndexNotReadyError):
        dense_search("Question", client=client, embedder=embedder, settings=config)
