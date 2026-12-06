import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from nyaya.config import Settings, get_settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder
from nyaya.ingest.index import get_client
from nyaya.models import Chunk


class IndexNotReadyError(RuntimeError):
    pass


def dense_search(
    query: str,
    k: int = 5,
    *,
    client: QdrantClient | None = None,
    embedder: DenseEmbedder | None = None,
    settings: Settings | None = None,
) -> list[Chunk]:
    if not query.strip() or not 1 <= k <= 100:
        raise ValueError("Provide a nonempty query and k between 1 and 100")
    config = settings or get_settings()
    own_client, own_embedder = client is None, embedder is None
    try:
        client = client or get_client(config)
        embedder = embedder or DenseEmbedder(config)
        info = client.get_collection(config.qdrant_collection)
        dense = info.config.params.vectors
        metadata = info.config.metadata or {}
        if (
            not isinstance(dense, dict)
            or "dense" not in dense
            or dense["dense"].size != embedder.size
            or dense["dense"].distance != models.Distance.COSINE
            or metadata.get("dense_model") != config.embed_model
        ):
            raise IndexNotReadyError("The index does not match the configured embedding model")
        result = client.query_points(
            collection_name=config.qdrant_collection,
            query=embedder.embed([query], query=True)[0],
            using="dense",
            limit=k,
            with_payload=True,
        )
        chunks: list[Chunk] = []
        for point in result.points:
            chunk = Chunk.model_validate(point.payload)
            if chunk.id != str(point.id):
                raise IndexNotReadyError("Indexed source metadata has inconsistent IDs")
            chunks.append(chunk)
        return chunks
    except (UnexpectedResponse, ResponseHandlingException, httpx.HTTPError, ValidationError):
        raise IndexNotReadyError(
            "Local search is unavailable; check Qdrant and run make ingest"
        ) from None
    finally:
        if own_embedder and embedder is not None:
            embedder.close()
        if own_client and client is not None:
            client.close()


def hybrid_search(
    query: str,
    k: int = 20,
    *,
    client: QdrantClient,
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    settings: Settings,
    act: str | None = None,
) -> list[Chunk]:
    if not query.strip() or not 1 <= k <= 100:
        raise ValueError("Provide a nonempty query and k between 1 and 100")
    try:
        info = client.get_collection(settings.qdrant_collection)
        vectors = info.config.params.vectors
        sparse_vectors = info.config.params.sparse_vectors or {}
        identity = info.config.metadata or {}
        if (
            not isinstance(vectors, dict)
            or "dense" not in vectors
            or vectors["dense"].size != dense.size
            or vectors["dense"].distance != models.Distance.COSINE
            or "sparse" not in sparse_vectors
            or sparse_vectors["sparse"].modifier != models.Modifier.IDF
            or identity.get("dense_model") != settings.embed_model
            or identity.get("sparse_model") != SparseEmbedder.model_name
        ):
            raise IndexNotReadyError("Hybrid index configuration does not match the models")
        act_filter = (
            models.Filter(
                must=[models.FieldCondition(key="act", match=models.MatchValue(value=act))]
            )
            if act
            else None
        )
        result = client.query_points(
            collection_name=settings.qdrant_collection,
            prefetch=[
                models.Prefetch(
                    query=dense.embed([query], query=True)[0],
                    using="dense",
                    limit=k,
                    filter=act_filter,
                ),
                models.Prefetch(
                    query=sparse.embed([query], query=True)[0],
                    using="sparse",
                    limit=k,
                    filter=act_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=act_filter,
            limit=k,
            with_payload=True,
        )
        chunks = [Chunk.model_validate(point.payload) for point in result.points]
        if any(
            chunk.id != str(point.id) for chunk, point in zip(chunks, result.points, strict=True)
        ):
            raise IndexNotReadyError("Indexed source metadata has inconsistent IDs")
        return chunks
    except (UnexpectedResponse, ResponseHandlingException, httpx.HTTPError, ValidationError):
        raise IndexNotReadyError(
            "Hybrid search is unavailable; check Qdrant and ingestion"
        ) from None
