import re
import secrets
from pathlib import Path


def main() -> None:
    path = Path(".env")
    if not path.exists():
        path.write_text(Path(".env.example").read_text(encoding="utf-8"), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^UI_PROXY_KEY=(.*)$", text, re.MULTILINE)
    if match and len(match[1].strip()) >= 32:
        print("Proxy key is configured; existing value preserved.")
        return
    line = "UI_PROXY_KEY=" + secrets.token_urlsafe(48)
    text = (
        re.sub(r"^UI_PROXY_KEY=.*$", lambda _: line, text, flags=re.MULTILINE)
        if match
        else (text.rstrip() + "\n" + line + "\n")
    )
    path.write_text(text, encoding="utf-8")
    print("Proxy key configured in the ignored local environment file.")


if __name__ == "__main__":
    main()
