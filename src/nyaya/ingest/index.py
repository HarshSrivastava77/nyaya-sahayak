import logging
from collections.abc import Sequence
from uuid import UUID

from qdrant_client import QdrantClient, models

from nyaya.config import Settings, get_settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder
from nyaya.models import Chunk

logger = logging.getLogger(__name__)


def get_client(settings: Settings | None = None) -> QdrantClient:
    config = settings or get_settings()
    return QdrantClient(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key.get_secret_value() or None,
        timeout=config.qdrant_timeout_seconds,
    )


def create_collection(client: QdrantClient, size: int, settings: Settings | None = None) -> None:
    config = settings or get_settings()
    identity = {"dense_model": config.embed_model, "sparse_model": SparseEmbedder.model_name}
    if client.collection_exists(config.qdrant_collection):
        collection = client.get_collection(config.qdrant_collection)
        dense = collection.config.params.vectors
        sparse = collection.config.params.sparse_vectors or {}
        if (
            not isinstance(dense, dict)
            or "dense" not in dense
            or dense["dense"].size != size
            or dense["dense"].distance != models.Distance.COSINE
            or "sparse" not in sparse
            or sparse["sparse"].modifier != models.Modifier.IDF
            or collection.config.metadata != identity
        ):
            raise ValueError(
                "Collection embedding configuration differs; use a new collection name"
            )
    else:
        client.create_collection(
            collection_name=config.qdrant_collection,
            vectors_config={
                "dense": models.VectorParams(size=size, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            metadata=identity,
        )
    for field in ("act", "section_no"):
        client.create_payload_index(
            collection_name=config.qdrant_collection,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def index_chunks(
    chunks: Sequence[Chunk],
    client: QdrantClient,
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    settings: Settings | None = None,
) -> int:
    config = settings or get_settings()
    if not chunks:
        raise ValueError("Cannot index an empty corpus")
    identifiers = [UUID(chunk.id) for chunk in chunks]
    if any(identifier.version != 5 for identifier in identifiers):
        raise ValueError("Chunk IDs must be deterministic UUID5 values")
    if len(set(identifiers)) != len(chunks):
        raise ValueError("Duplicate chunk IDs detected")
    create_collection(client, dense.size, config)
    for start in range(0, len(chunks), config.embed_batch_size):
        batch = chunks[start : start + config.embed_batch_size]
        texts = [chunk.text for chunk in batch]
        dense_vectors = dense.embed(texts)
        sparse_vectors = sparse.embed(texts)
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={"dense": dense_vector, "sparse": sparse_vector},
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, dense_vector, sparse_vector in zip(
                batch, dense_vectors, sparse_vectors, strict=True
            )
        ]
        client.upsert(collection_name=config.qdrant_collection, points=points, wait=True)
        logger.info("Indexed batch", extra={"completed": start + len(batch), "total": len(chunks)})
    return len(chunks)
