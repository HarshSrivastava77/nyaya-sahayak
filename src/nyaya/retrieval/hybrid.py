import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from nyaya.config import Settings, get_settings
from nyaya.embeddings import DenseEmbedder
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
