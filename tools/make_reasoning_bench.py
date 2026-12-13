#!/usr/bin/env python3
"""Writes the frozen reasoning bench into data/bench/reasoning/ (not in git).

Four parts, one JSON-lines file each (settings in content/reasoning_bench.json):
  maths.jsonl     GSM8K main/test (MIT), downloaded once and checked by SHA-256
  coding.jsonl    OpenAI HumanEval (MIT), downloaded once and checked by SHA-256
  logic.jsonl     generated puzzles (tools/reasoning_logic.py)
  recall.jsonl    questions about generated projects in recall_projects/
                  (tools/reasoning_recall.py)
Every line holds an id, part, level, prompt (or project file and question),
answer and how to grade it. Score a model with tools/reasoning_bench.py.

Usage: .tools/py/bin/python -I tools/make_reasoning_bench.py
Needs pyarrow (installed in .tools/py) to read the downloaded parquet files.
The same settings always write the same files.
"""

import hashlib
import json
import pathlib
import random
import sys
import urllib.request

import pyarrow.parquet

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reasoning_logic  # noqa: E402
import reasoning_recall  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "reasoning_bench.json"
DOWNLOAD_FOLDER_NAME = "downloads"
RECALL_FOLDER_NAME = "recall_projects"
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def main() -> int:
    settings = json.loads(SETTINGS_PATH.read_text())
    bench_folder = PROJECT_ROOT / settings["bench_folder"]
    bench_folder.mkdir(parents=True, exist_ok=True)

    maths_table = download_checked(settings["maths"], bench_folder / DOWNLOAD_FOLDER_NAME)
    coding_table = download_checked(settings["coding"], bench_folder / DOWNLOAD_FOLDER_NAME)
    parts = {
        "maths": make_maths_items(maths_table, settings["maths"]),
        "coding": make_coding_items(coding_table, settings["coding"]),
        "logic": reasoning_logic.make_logic_items(settings["logic"]),
        "recall": make_recall_items(settings["recall"], bench_folder / RECALL_FOLDER_NAME),
    }
    for part, items in parts.items():
        path = bench_folder / f"{part}.jsonl"
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))
        print(f"{part}: {len(items)} items, {path.stat().st_size:,} bytes in {path}")
    return 0


def download_checked(source: dict, folder: pathlib.Path) -> pyarrow.Table:
    """Downloads a parquet file once, checks its SHA-256 and reads it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / source["download_name"]
    if not path.exists():
        print(f"Downloading {source['source_url']}")
        partial_path = path.with_suffix(".partial")
        with urllib.request.urlopen(source["source_url"]) as response, open(partial_path, "wb") as file:
            while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                file.write(chunk)
        partial_path.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {source['sha256']}: delete it and download again")
    return pyarrow.parquet.read_table(path)


def make_maths_items(table: pyarrow.Table, settings: dict) -> list:
    items = []
    for number, row in enumerate(table.to_pylist()):
        # GSM8K worked answers end with "#### <final number>", sometimes with thousands commas.
        final_answer = row["answer"].split(settings["final_answer_marker"])[-1].strip().replace(",", "")
        if not final_answer.removeprefix("-").isdigit():
            raise ValueError(f"GSM8K test answer {number} is not a whole number: {final_answer!r}")
        items.append({
            "id": f"maths/{number}",
            "part": "maths",
            "level": "all",
            "prompt": settings["instructions"] + "\n\n" + row["question"],
            "answer": final_answer,
            "grading": "number",
        })
    return items


def make_coding_items(table: pyarrow.Table, settings: dict) -> list:
    items = []
    for row in table.to_pylist():
        items.append({
            "id": row["task_id"],
            "part": "coding",
            "level": "all",
            "prompt": settings["instructions"] + "\n\n" + row["prompt"],
            "function_start": row["prompt"],
            # The reference program: the dataset's own solution, used by the perfect reference model.
            "answer": row["prompt"] + row["canonical_solution"],
            "tests": row["test"],
            "entry_point": row["entry_point"],
            "grading": "code",
        })
    return items


def make_recall_items(settings: dict, project_folder: pathlib.Path) -> list:
    project_folder.mkdir(parents=True, exist_ok=True)
    generator = random.Random(settings["seed"])
    items = []
    for project_number in range(settings["project_count"]):
        text, questions = reasoning_recall.make_recall_project(generator, settings)
        project_name = f"project_{project_number:02d}.txt"
        (project_folder / project_name).write_text(text)
        for question_number, question in enumerate(questions):
            items.append({
                "id": f"recall/{project_number}/{question_number}",
                "part": "recall",
                "level": f"{question['level']}, depth {question['planned_depths'][0]}",
                "introduction": settings["introduction"],
                "project_file": f"{RECALL_FOLDER_NAME}/{project_name}",
                "question": question["question"] + " Answer with the number only.",
                "answer": question["answer"],
                "grading": "number",
                "planned_depths": question["planned_depths"],
                "depths": question["depths"],
            })
    return items


if __name__ == "__main__":
    raise SystemExit(main())
