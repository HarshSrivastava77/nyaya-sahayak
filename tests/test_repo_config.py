from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _lines(name: str) -> set[str]:
    return {line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}


def test_local_environments_are_ignored_by_git_and_docker() -> None:
    for name in (".gitignore", ".dockerignore"):
        entries = _lines(name)
        assert ".venv-local/" in entries, name
        assert ".uv-cache/" in entries, name


def test_ci_checks_formatting_and_installs_from_the_lockfile() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "uv sync --frozen" in workflow
    assert "uv run ruff format --check ." in workflow
