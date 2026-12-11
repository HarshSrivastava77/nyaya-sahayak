import math
from threading import Lock

from fastembed.rerank.cross_encoder import TextCrossEncoder

from nyaya.config import Settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder
from nyaya.ingest.index import get_client
from nyaya.models import AskResponse, Chunk
from nyaya.retrieval.hybrid import hybrid_search


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: TextCrossEncoder | None = None
        self._lock = Lock()

    def rank(self, query: str, chunks: list[Chunk], k: int) -> list[Chunk]:
        if k < 1:
            raise ValueError("Reranking requires a positive k")
        if not chunks:
            return []
        with self._lock:
            if self._model is None:
                self._model = TextCrossEncoder(
                    model_name=self.settings.rerank_model,
                    cache_dir=str(self.settings.embed_cache_dir.expanduser()),
                    threads=self.settings.embed_threads,
                    providers=["CPUExecutionProvider"],
                )
            model = self._model
        # ONNX Runtime sessions allow concurrent inference, so scoring runs outside the lock.
        scores = list(model.rerank(query, [chunk.text for chunk in chunks]))
        if len(scores) != len(chunks) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Reranker returned invalid scores")
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda item: item[1], reverse=True)
        return [chunk for chunk, _ in ranked[:k]]


class HybridRetriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = get_client(settings)
        self._dense: DenseEmbedder | None = None
        self._sparse: SparseEmbedder | None = None
        self.reranker = Reranker(settings)
        self._lock = Lock()

    def retrieve(self, query: str, k: int = 3, *, act: str | None = None) -> list[Chunk]:
        with self._lock:
            if self._dense is None:
                self._dense = DenseEmbedder(self.settings)
            if self._sparse is None:
                self._sparse = SparseEmbedder(self.settings)
            dense, sparse = self._dense, self._sparse
        chunks = hybrid_search(
            query,
            max(k, self.settings.top_k_retrieve),
            client=self.client,
            dense=dense,
            sparse=sparse,
            settings=self.settings,
            act=act,
        )
        return self.reranker.rank(query, chunks, k)

    def close(self) -> None:
        with self._lock:
            self.client.close()
            if self._dense is not None:
                self._dense.close()
                self._dense = None
            self._sparse = None


class HybridService:
    def __init__(self, settings: Settings) -> None:
        from nyaya.baseline import BaselineService

        self.settings = settings
        self._retriever: HybridRetriever | None = None
        self._lock = Lock()
        self._baseline = BaselineService(settings, retriever=self.retrieve)

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        with self._lock:
            if self._retriever is None:
                self._retriever = HybridRetriever(self.settings)
            retriever = self._retriever
        return retriever.retrieve(query, self.settings.top_k_rerank)

    def answer(self, question: str) -> AskResponse:
        return self._baseline.answer(question).model_copy(update={"route": "hybrid"})

    def close(self) -> None:
        self._baseline.close()
        if self._retriever is not None:
            self._retriever.close()
