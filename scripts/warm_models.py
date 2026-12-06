from fastembed.rerank.cross_encoder import TextCrossEncoder

from nyaya.config import get_settings
from nyaya.embeddings import DenseEmbedder, SparseEmbedder


def main() -> None:
    settings = get_settings()
    dense = DenseEmbedder(settings)
    try:
        dense.embed(["Startup model readiness check"])
        SparseEmbedder(settings).embed(["Startup model readiness check"])
        model = TextCrossEncoder(
            model_name=settings.rerank_model,
            cache_dir=str(settings.embed_cache_dir.expanduser()),
            threads=settings.embed_threads,
            providers=["CPUExecutionProvider"],
        )
        list(model.rerank("readiness", ["Startup model readiness check"]))
    finally:
        dense.close()


if __name__ == "__main__":
    main()
