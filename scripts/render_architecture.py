from pathlib import Path

import pymupdf


def main() -> None:
    with pymupdf.open("docs/architecture.svg") as source:
        pdf = source.convert_to_pdf()
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        document[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save("docs/architecture.png")
    print(Path("docs/architecture.png"))


if __name__ == "__main__":
    main()
