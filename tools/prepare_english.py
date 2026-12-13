#!/usr/bin/env python3
"""Turns PG-19 books into the PMM's English training files.

Project Gutenberg texts are hard-wrapped at about 70 characters. Trained on
them as they are, the PMM would learn to break lines mid-sentence, so each
paragraph is joined into one line. Paragraphs stay separated by a blank line,
and books are separated by a zero byte (the PMM's document separator).

The PG-19 test books are not used here: they are kept out of training
for the frozen test suite.

Usage: python3 tools/prepare_english.py data/datasets/pg19 data/prepared
Writes english_train.bin and english_validation.bin.
"""

import pathlib
import sys

DOCUMENT_SEPARATOR = b"\x00"
SPLITS = {"train": "english_train.bin", "validation": "english_validation.bin"}


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    dataset_folder = pathlib.Path(sys.argv[1])
    output_folder = pathlib.Path(sys.argv[2])
    output_folder.mkdir(parents=True, exist_ok=True)

    for split_name, output_name in SPLITS.items():
        book_paths = sorted((dataset_folder / split_name).glob("*.txt"))
        if not book_paths:
            print(f"No books found in {dataset_folder / split_name}")
            return 1
        output_path = output_folder / output_name
        total_bytes = write_split(book_paths, output_path)
        print(f"{split_name}: {len(book_paths)} books, {total_bytes / 1e9:.3f} GB -> {output_path}", flush=True)
    return 0


def write_split(book_paths: list, output_path: pathlib.Path) -> int:
    partial_path = output_path.with_name(output_path.name + ".partial")
    total_bytes = 0
    with open(partial_path, "wb") as output:
        for book_path in book_paths:
            text = book_path.read_text(encoding="utf-8", errors="replace")
            encoded = unwrap_paragraphs(text).encode("utf-8") + DOCUMENT_SEPARATOR
            output.write(encoded)
            total_bytes += len(encoded)
    partial_path.replace(output_path)
    return total_bytes


def unwrap_paragraphs(text: str) -> str:
    paragraphs = []
    current_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            current_lines.append(stripped)
            continue
        if current_lines:
            paragraphs.append(" ".join(current_lines))
            current_lines = []
    if current_lines:
        paragraphs.append(" ".join(current_lines))
    # The zero byte is the document separator, so it must not appear inside a book.
    return "\n\n".join(paragraphs).replace("\x00", "")


if __name__ == "__main__":
    sys.exit(main())
