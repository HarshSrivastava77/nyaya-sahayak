from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import models

from nyaya.config import Settings
from nyaya.embeddings import SparseEmbedder
from nyaya.models import Chunk
from nyaya.retrieval.hybrid import IndexNotReadyError, hybrid_search
from nyaya.retrieval.rerank import Reranker


def test_hybrid_fuses_named_vectors_and_filters_both_prefetches(
    sample_sources: list[Chunk],
) -> None:
    settings = Settings(_env_file=None)
    client, dense, sparse = MagicMock(), MagicMock(), MagicMock()
    dense.size = 3
    dense.embed.return_value = [[0.1, 0.2, 0.3]]
    sparse.embed.return_value = [models.SparseVector(indices=[1], values=[0.5])]
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
                sparse_vectors={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            ),
            metadata={
                "dense_model": settings.embed_model,
                "sparse_model": SparseEmbedder.model_name,
            },
        )
    )
    client.query_points.return_value.points = [
        SimpleNamespace(id=chunk.id, payload=chunk.model_dump(mode="json"))
        for chunk in sample_sources
    ]
    assert (
        hybrid_search(
            "cheating",
            client=client,
            dense=dense,
            sparse=sparse,
            settings=settings,
            act="Bharatiya Nyaya Sanhita",
        )
        == sample_sources
    )
    args = client.query_points.call_args.kwargs
    assert args["query"].fusion == models.Fusion.RRF
    assert [query.using for query in args["prefetch"]] == ["dense", "sparse"]
    assert all(query.filter == args["query_filter"] for query in args["prefetch"])
    client.get_collection.return_value.config.metadata["sparse_model"] = "wrong"
    with pytest.raises(IndexNotReadyError):
        hybrid_search("query", client=client, dense=dense, sparse=sparse, settings=settings)


def test_reranker_is_lazy_and_uses_scores_without_losing_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    sample_sources: list[Chunk],
) -> None:
    constructor = MagicMock()
    constructor.return_value.rerank.return_value = [0.1, 0.9, 0.5, 0.2, 0.3]
    monkeypatch.setattr("nyaya.retrieval.rerank.TextCrossEncoder", constructor)
    ranker = Reranker(Settings(_env_file=None))
    assert ranker.rank("query", [], 2) == []
    constructor.assert_not_called()
    assert ranker.rank("query", sample_sources, 2) == [sample_sources[1], sample_sources[2]]
    ranker.rank("query", sample_sources, 1)
    constructor.assert_called_once()
    constructor.return_value.rerank.return_value = [float("nan")]
    with pytest.raises(ValueError, match="invalid scores"):
        ranker.rank("query", sample_sources, 1)
