import json

from nyaya.config import get_settings


def main() -> None:
    settings = get_settings()
    checks = {
        "generator_key_configured": bool(settings.groq_api_key.get_secret_value()),
        "proxy_key_configured": len(settings.ui_proxy_key.get_secret_value()) >= 32,
        "qdrant_cloud_configured": settings.qdrant_url.startswith("https://")
        and bool(settings.qdrant_api_key.get_secret_value()),
        "redis_tls_configured": settings.redis_url.get_secret_value().startswith("rediss://"),
        "langfuse_configured": bool(settings.langfuse_public_key)
        and bool(settings.langfuse_secret_key.get_secret_value()),
        "public_api_configured": settings.api_url.startswith("https://"),
    }
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
