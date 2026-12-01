import math
from collections.abc import Sequence

import tiktoken
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from openai import APIConnectionError, APIStatusError, OpenAI
from qdrant_client.models import SparseVector
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from nyaya.config import Settings, get_settings


class DenseEmbedder:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.embed_model
        self.local: TextEmbedding | None = None
        self.remote: OpenAI | None = None
        if self.model_name in {"text-embedding-3-small", "openai/text-embedding-3-small"}:
            key = self.settings.openai_api_key.get_secret_value()
            if not key:
                raise ValueError("OPENAI_API_KEY is required for the selected embedding model")
            self.remote = OpenAI(
                api_key=key, timeout=self.settings.llm_timeout_seconds, max_retries=0
            )
            self.size = 1536
        else:
            if self.model_name == "BAAI/bge-m3":
                supported = {model["model"] for model in TextEmbedding.list_supported_models()}
                if self.model_name not in supported:
                    TextEmbedding.add_custom_model(
                        model=self.model_name,
                        pooling=PoolingType.CLS,
                        normalization=True,
                        sources=ModelSource(hf="Xenova/bge-m3"),
                        dim=1024,
                        model_file="onnx/model.onnx",
                    )
            self.local = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.settings.embed_cache_dir.expanduser()),
                threads=self.settings.embed_threads,
                providers=["CPUExecutionProvider"],
            )
            self.size = self.local.embedding_size

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        if self.local is not None:
            tokenizer = getattr(self.local.model, "tokenizer", None)
            if tokenizer is None:
                raise ValueError("Selected local model does not expose its text context guard")
            if any(item.overflowing for item in tokenizer.encode_batch(list(texts))):
                raise ValueError(
                    "Embedding input exceeds model context; choose a longer-context model"
                )
            vectors = (
                self.local.query_embed(list(texts))
                if query
                else self.local.embed(list(texts), batch_size=self.settings.embed_batch_size)
            )
            result = [vector.tolist() for vector in vectors]
        else:
            encoding = tiktoken.get_encoding("cl100k_base")
            if any(len(encoding.encode(text, disallowed_special=())) > 8191 for text in texts):
                raise ValueError("Embedding input exceeds model context")
            assert self.remote is not None

            def retryable(error: BaseException) -> bool:
                return isinstance(error, APIConnectionError) or (
                    isinstance(error, APIStatusError) and error.status_code >= 500
                )

            try:
                response = Retrying(
                    retry=retry_if_exception(retryable),
                    stop=stop_after_attempt(self.settings.llm_max_attempts),
                    wait=wait_exponential(multiplier=1, max=5),
                    reraise=True,
                )(self.remote.embeddings.create, model="text-embedding-3-small", input=list(texts))
            except (APIConnectionError, APIStatusError):
                raise RuntimeError(
                    "Embedding provider request failed; check credentials or quota"
                ) from None
            ordered = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in ordered] != list(range(len(texts))):
                raise ValueError("Embedding provider returned incomplete or duplicate rows")
            result = [item.embedding for item in ordered]
        if len(result) != len(texts) or any(
            len(vector) != self.size or not all(math.isfinite(value) for value in vector)
            for vector in result
        ):
            raise ValueError("Embedding output has an invalid count, dimension or value")
        return result

    def close(self) -> None:
        if self.remote is not None:
            self.remote.close()


class SparseEmbedder:
    model_name = "Qdrant/bm25"

    def __init__(self, settings: Settings | None = None) -> None:
        config = settings or get_settings()
        self.model = SparseTextEmbedding(
            model_name=self.model_name, cache_dir=str(config.embed_cache_dir.expanduser())
        )

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[SparseVector]:
        vectors = self.model.query_embed(list(texts)) if query else self.model.embed(list(texts))
        result = [
            SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())
            for vector in vectors
        ]
        if len(result) != len(texts) or any(
            len(vector.indices) != len(vector.values)
            or len(set(vector.indices)) != len(vector.indices)
            or not all(math.isfinite(value) for value in vector.values)
            for vector in result
        ):
            raise ValueError("Sparse embeddings have an invalid count or values")
        return result
