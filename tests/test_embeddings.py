from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nyaya.config import Settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder


def _array(values: list[float] | list[int]) -> SimpleNamespace:
    return SimpleNamespace(tolist=lambda: values)


@pytest.fixture
def local_factory(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    factory = MagicMock()
    local = factory.return_value
    local.embedding_size = 3
    local.model.tokenizer.encode_batch.side_effect = lambda texts: [
        SimpleNamespace(overflowing=[]) for _ in texts
    ]
    local.embed.side_effect = lambda texts, **kwargs: [_array([0.1, 0.2, 0.3]) for _ in texts]
    local.query_embed.side_effect = lambda texts: [_array([0.3, 0.2, 0.1]) for _ in texts]
    monkeypatch.setattr("nyaya.embeddings.TextEmbedding", factory)
    return factory


def test_local_document_and_query_embeddings(local_factory: MagicMock) -> None:
    embedder = DenseEmbedder(Settings(_env_file=None))
    assert embedder.embed(["statute text"]) == [[0.1, 0.2, 0.3]]
    assert embedder.embed(["question"], query=True) == [[0.3, 0.2, 0.1]]
    assert embedder.size == 3
    assert local_factory.call_args.kwargs["providers"] == ["CPUExecutionProvider"]


def test_truncation_fails_before_inference(local_factory: MagicMock) -> None:
    embedder = DenseEmbedder(Settings(_env_file=None))
    tokenizer = local_factory.return_value.model.tokenizer
    tokenizer.encode_batch.side_effect = None
    tokenizer.encode_batch.return_value = [SimpleNamespace(overflowing=[object()])]
    with pytest.raises(ValueError, match="exceeds model context"):
        embedder.embed(["too long"])
    local_factory.return_value.embed.assert_not_called()


@pytest.mark.parametrize("vector", [[0.1], [float("nan"), 0.1, 0.2]])
def test_invalid_dense_vectors_are_rejected(local_factory: MagicMock, vector: list[float]) -> None:
    embedder = DenseEmbedder(Settings(_env_file=None))
    local_factory.return_value.embed.side_effect = None
    local_factory.return_value.embed.return_value = [_array(vector)]
    with pytest.raises(ValueError, match="invalid count, dimension or value"):
        embedder.embed(["body"])


def test_bge_m3_registers_a_normalized_onnx_model(local_factory: MagicMock) -> None:
    local_factory.list_supported_models.return_value = []
    DenseEmbedder(Settings(_env_file=None, embed_model="BAAI/bge-m3"))
    registration = local_factory.add_custom_model.call_args.kwargs
    assert registration["dim"] == 1024
    assert registration["normalization"] is True
    assert registration["sources"].hf == "Xenova/bge-m3"


def test_remote_embeddings_require_a_separate_key(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = MagicMock()
    monkeypatch.setattr("nyaya.embeddings.OpenAI", factory)
    settings = Settings(
        _env_file=None,
        embed_model="openai/text-embedding-3-small",
        openai_api_key="",
        groq_api_key="groq-test",
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        DenseEmbedder(settings)
    factory.assert_not_called()


def test_remote_embeddings_restore_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = MagicMock()
    factory.return_value.embeddings.create.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[0.2] * 1536),
            SimpleNamespace(index=0, embedding=[0.1] * 1536),
        ]
    )
    monkeypatch.setattr("nyaya.embeddings.OpenAI", factory)
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1]
    monkeypatch.setattr("nyaya.embeddings.tiktoken.get_encoding", lambda _: tokenizer)
    settings = Settings(
        _env_file=None, embed_model="openai/text-embedding-3-small", openai_api_key="test-key"
    )
    embedder = DenseEmbedder(settings)
    result = embedder.embed(["first", "second"])
    assert [vector[0] for vector in result] == [0.1, 0.2]
    embedder.close()
    factory.return_value.close.assert_called_once()


def test_sparse_vectors_keep_indices_and_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = MagicMock()
    factory.return_value.embed.return_value = [
        SimpleNamespace(indices=_array([1, 9]), values=_array([0.3, 0.4])),
    ]
    monkeypatch.setattr("nyaya.embeddings.SparseTextEmbedding", factory)
    vector = SparseEmbedder(Settings(_env_file=None)).embed(["body"])[0]
    assert vector.indices == [1, 9]
    assert vector.values == [0.3, 0.4]


def test_sparse_missing_rows_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = MagicMock()
    factory.return_value.embed.return_value = []
    monkeypatch.setattr("nyaya.embeddings.SparseTextEmbedding", factory)
    with pytest.raises(ValueError, match="invalid count"):
        SparseEmbedder(Settings(_env_file=None)).embed(["body"])
