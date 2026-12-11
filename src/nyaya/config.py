from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from nyaya.models import ModelPrice


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "NyayaSahayak"
    app_env: Literal["development", "production"] = "development"
    default_mode: Literal["baseline", "hybrid", "agentic"] = "agentic"
    api_url: str = "http://localhost:8000"
    ui_proxy_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    api_timeout_seconds: float = Field(default=180, gt=0, le=600)
    request_timeout_seconds: float = Field(default=120, gt=0, le=600)
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=604800, ge=60, le=604800)
    cache_similarity: float = Field(default=0.95, ge=0.95, le=1)
    cache_max_entries: int = Field(default=256, ge=1, le=2000)
    cache_namespace: str = "two-acts-v1"
    rate_limit_enabled: bool = True
    rate_limit: str = "20/hour"
    rate_limit_storage_uri: SecretStr = Field(default_factory=lambda: SecretStr(""))
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    groq_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    groq_fallback_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    openai_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    llm_model: str = "groq/openai/gpt-oss-20b"
    judge_model: str = "groq/openai/gpt-oss-20b"
    embed_model: str = "jinaai/jina-embeddings-v2-small-en"
    embed_batch_size: int = Field(default=8, ge=1, le=128)
    embed_threads: int = Field(default=2, ge=1, le=16)
    embed_cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache/nyaya/fastembed")
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    qdrant_collection: str = "laws"
    qdrant_timeout_seconds: int = Field(default=30, ge=1, le=120)
    redis_url: SecretStr = Field(default_factory=lambda: SecretStr("redis://localhost:6379/0"))
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    langfuse_host: str = "https://cloud.langfuse.com"
    top_k_retrieve: int = Field(default=20, ge=1, le=100)
    top_k_rerank: int = Field(default=3, ge=1, le=20)
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    max_rewrites: int = Field(default=2, ge=0, le=2)
    graph_max_calls: int = Field(default=10, ge=1, le=16)
    graph_token_budget: int = Field(default=24000, ge=1024, le=64000)
    graph_judge_prompt_token_budget: int = Field(default=4096, ge=1024, le=16384)
    ipc_mapping_path: Path = Path("data/ipc_bns_mapping.csv")
    llm_timeout_seconds: float = Field(default=30, gt=0, le=120)
    llm_max_attempts: int = Field(default=2, ge=1, le=3)
    llm_max_retry_wait_seconds: float = Field(default=30, ge=0, le=60)
    llm_max_output_tokens: int = Field(default=1024, ge=1, le=4096)
    llm_prompt_token_budget: int = Field(default=2000, ge=128, le=16384)
    eval_judge_prompt_token_budget: int = Field(default=4096, ge=128, le=16384)
    eval_judge_max_output_tokens: int = Field(default=3072, ge=1024, le=4096)
    eval_seed: int = 42
    eval_max_calls: int = Field(default=10, ge=0, le=1000)
    eval_call_interval_seconds: float = Field(default=15, ge=0, le=60)
    model_prices_inr: dict[str, ModelPrice] = Field(
        default_factory=lambda: {
            "groq/openai/gpt-oss-20b": ModelPrice(input_inr_per_million=0, output_inr_per_million=0)
        }
    )

    @model_validator(mode="after")
    def validate_retrieval_limits(self) -> "Settings":
        if self.app_env == "production" and len(self.ui_proxy_key.get_secret_value()) < 32:
            raise ValueError("Set UI_PROXY_KEY to at least 32 random characters for production")
        if self.top_k_rerank > self.top_k_retrieve:
            raise ValueError("TOP_K_RERANK must not exceed TOP_K_RETRIEVE")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
