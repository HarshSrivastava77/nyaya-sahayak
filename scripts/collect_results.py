import argparse
from pathlib import Path

from nyaya.evaluation.results import ResultStore, RunResult, atomic_write


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preserve an evaluation snapshot from another checkout"
    )
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    text = args.source.read_text(encoding="utf-8")
    result = RunResult.model_validate_json(text)
    if args.source.stem != result.name:
        parser.error("Result filename must match its run name")
    destination = Path("eval/results") / args.source.name
    if destination.resolve() == args.source.resolve():
        parser.error("Source and destination must differ")
    with ResultStore(destination).locked():
        if destination.exists():
            prior = RunResult.model_validate_json(destination.read_text(encoding="utf-8"))
            if prior.config != result.config:
                parser.error("Refusing to replace a different evaluation configuration")
        atomic_write(destination, text)
    print(f"Preserved {destination}; scores and configuration unchanged.")


if __name__ == "__main__":
    main()
