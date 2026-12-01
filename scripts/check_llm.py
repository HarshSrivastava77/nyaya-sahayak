import argparse
import sys

from nyaya.config import get_settings
from nyaya.cost import cost_inr
from nyaya.llm import LLMError, chat


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check local configuration or send a short greeting"
    )
    parser.add_argument(
        "--config-only", action="store_true", help="Check without contacting a provider"
    )
    args = parser.parse_args()
    settings = get_settings()
    key = (
        settings.groq_api_key if settings.llm_model.startswith("groq/") else settings.openai_api_key
    )
    if not key.get_secret_value().strip():
        print("Provider API key is missing from local configuration.", file=sys.stderr)
        return 1
    print(f"Model: {settings.llm_model}")
    print("Provider key is configured.")
    if args.config_only:
        return 0
    try:
        answer, usage = chat([{"role": "user", "content": "Say hi in one short sentence."}])
    except LLMError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(answer)
    print(f"Input tokens: {usage.prompt_tokens}; output tokens: {usage.completion_tokens}")
    print(f"Configured cost (INR): {cost_inr(usage, settings.llm_model)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
