#!/usr/bin/env python3
"""Scores any model on the frozen reasoning bench (docs/CONTEST.md, Reasoning bench).

A model is just a program: it reads one prompt on stdin and writes its answer
on stdout. It is started once per question, in the project folder.

Grading is exact and automatic:
  maths   the last number in the reply must equal GSM8K's final answer
  coding  the reply's code must pass HumanEval's tests inside the sandbox
          (tools/reasoning_sandbox.py)
  logic   the last number, or the last puzzle person named, must be the answer
  recall  the last number in the reply must equal the planted answer

Results: one row per part and level appended to data/bench/reasoning/results.csv,
and every prompt's reply in data/bench/reasoning/answers/<model>_<time>.jsonl.

Usage:
  .tools/py/bin/python -I tools/reasoning_bench.py --model-name NAME --model "COMMAND"
      [--parts maths,coding,logic,recall] [--per-level N]
--per-level N scores only the first N items of each level (for slow models).
Make the bench first with tools/make_reasoning_bench.py.
"""

import argparse
import csv
import datetime
import decimal
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reasoning_sandbox  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "reasoning_bench.json"
PARTS = ["maths", "coding", "logic", "recall"]
# Whole numbers with optional thousands commas and decimals: "18", "-3", "1,250", "2.50".
NUMBER_PATTERN = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
CODE_FENCE_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
RESULT_COLUMNS = ["finished_at", "model", "part", "level", "items", "correct", "accuracy", "chance",
                  "model_errors", "timeouts", "mean_seconds"]
STDERR_SHOWN_CHARACTERS = 2000


def main() -> int:
    arguments = parse_arguments()
    settings = read_settings()
    bench_folder = PROJECT_ROOT / settings["bench_folder"]
    parts = arguments.parts.split(",")
    for part in parts:
        if part not in PARTS:
            raise ValueError(f"unknown part {part!r}; parts are {', '.join(PARTS)}")

    started_at = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    answers_folder = bench_folder / settings["answers_folder"]
    answers_folder.mkdir(parents=True, exist_ok=True)
    answers_path = answers_folder / f"{arguments.model_name}_{started_at}.jsonl"
    model_command = shlex.split(arguments.model)
    rows = []
    with open(answers_path, "w") as answers_file:
        for part in parts:
            items = select_per_level(load_items(bench_folder, part), arguments.per_level)
            records = []
            for number, item in enumerate(items, start=1):
                record = answer_and_grade(model_command, item, settings)
                records.append(record)
                answers_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                answers_file.flush()
                print(f"{part} {number}/{len(items)} {item['id']}: {'right' if record['correct'] else 'wrong'}"
                      f" ({record['seconds']:.1f} s)", flush=True)
            rows += summary_rows(arguments.model_name, part, records)

    write_results(bench_folder / settings["results_file"], rows)
    print_summary(rows)
    print(f"Replies: {answers_path}")
    return 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a model on the frozen reasoning bench.")
    parser.add_argument("--model-name", required=True, help="name used in the results file")
    parser.add_argument("--model", required=True, help="command that reads a prompt on stdin and writes the answer")
    parser.add_argument("--parts", default=",".join(PARTS), help="comma-separated parts to score")
    parser.add_argument("--per-level", type=int, default=0, help="score only the first N items of each level; 0 = all")
    return parser.parse_args()


def read_settings() -> dict:
    return json.loads(SETTINGS_PATH.read_text())


def load_items(bench_folder: pathlib.Path, part: str) -> list:
    """The part's items, each with the full prompt a model is given."""
    path = bench_folder / f"{part}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run tools/make_reasoning_bench.py first")
    items = [json.loads(line) for line in path.read_text().splitlines()]
    if part != "recall":
        return items
    # Recall prompts share a few large projects, stored once each.
    project_texts = {}
    for item in items:
        project_file = item["project_file"]
        if project_file not in project_texts:
            project_texts[project_file] = (bench_folder / project_file).read_text()
        item["prompt"] = item["introduction"] + "\n\n" + project_texts[project_file] + "\n" + item["question"]
    return items


def select_per_level(items: list, per_level: int) -> list:
    if per_level == 0:
        return items
    taken_per_level = {}
    selected = []
    for item in items:
        taken = taken_per_level.get(item["level"], 0)
        if taken < per_level:
            selected.append(item)
            taken_per_level[item["level"]] = taken + 1
    return selected


def answer_and_grade(model_command: list, item: dict, settings: dict) -> dict:
    reply, seconds, error, timed_out = ask_model(model_command, item["prompt"], settings["runner"]["answer_seconds"])
    correct = False
    grading_note = ""
    if error == "" and not timed_out:
        correct, grading_note = grade(item, reply, settings["sandbox"])
    kept_characters = settings["runner"]["kept_reply_characters"]
    return {
        "id": item["id"],
        "part": item["part"],
        "level": item["level"],
        "answer": item["answer"] if item["grading"] != "code" else "(reference program)",
        "reply": reply[:kept_characters],
        "correct": correct,
        "grading_note": grading_note,
        "model_error": error,
        "timed_out": timed_out,
        "seconds": seconds,
        "chance": item.get("chance"),
    }


def ask_model(model_command: list, prompt: str, answer_seconds: float) -> tuple:
    """Returns (reply, seconds, error text or "", timed out)."""
    start = time.monotonic()
    # Its own session, so a timeout also stops any program the model started (pmm_chat_model starts pmm_chat).
    process = subprocess.Popen(model_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               cwd=PROJECT_ROOT, start_new_session=True)
    try:
        output, error_output = process.communicate(prompt.encode(), timeout=answer_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        return "", time.monotonic() - start, "", True
    seconds = time.monotonic() - start
    reply = output.decode("utf-8", errors="replace")
    if process.returncode != 0:
        error = error_output.decode("utf-8", errors="replace")[-STDERR_SHOWN_CHARACTERS:]
        print(f"model exited with {process.returncode}: {error}", file=sys.stderr)
        return reply, seconds, f"exit {process.returncode}: {error}", False
    return reply, seconds, "", False


def grade(item: dict, reply: str, sandbox_settings: dict) -> tuple:
    """Returns (correct, note)."""
    if item["grading"] == "number":
        return grade_number(reply, item["answer"])
    if item["grading"] == "name":
        return grade_name(reply, item["answer"], item["choices"])
    if item["grading"] == "code":
        return grade_code(reply, item, sandbox_settings)
    raise ValueError(f"item {item['id']} has unknown grading {item['grading']!r}")


def grade_number(reply: str, answer: str) -> tuple:
    found = last_number(reply)
    if found is None:
        return False, "no number in the reply"
    return found == decimal.Decimal(answer), f"last number {found}"


def last_number(text: str):
    """The last number written in text, as a Decimal, or None."""
    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return decimal.Decimal(matches[-1].replace(",", ""))


def grade_name(reply: str, answer: str, choices: list) -> tuple:
    """The puzzle person named last in the reply must be the answer."""
    last_named = None
    last_position = -1
    for name in choices:
        for match in re.finditer(rf"\b{re.escape(name)}\b", reply, flags=re.IGNORECASE):
            if match.start() > last_position:
                last_position = match.start()
                last_named = name
    if last_named is None:
        return False, "no person from the puzzle named"
    return last_named == answer, f"last named {last_named}"


def grade_code(reply: str, item: dict, sandbox_settings: dict) -> tuple:
    program = coding_program(reply, item)
    result = reasoning_sandbox.run_python(program, sandbox_settings)
    if result.timed_out:
        return False, "tests timed out"
    if not result.passed:
        return False, f"tests failed with exit {result.exit_code}: {result.output}"
    return True, "tests passed"


def coding_program(reply: str, item: dict) -> str:
    """The reply's code followed by the dataset's tests.

    Code inside a ``` fence is taken from the first fence, otherwise the whole
    reply. A reply that does not define the function itself is read as the
    function's body, continuing the given start (HumanEval's completion style).
    """
    fence = CODE_FENCE_PATTERN.search(reply)
    code = fence.group(1) if fence else reply
    if f"def {item['entry_point']}(" not in code:
        code = item["function_start"] + code
    return code + "\n\n" + item["tests"] + f"\n\ncheck({item['entry_point']})\n"


def summary_rows(model_name: str, part: str, records: list) -> list:
    finished_at = datetime.datetime.now().isoformat(timespec="seconds")
    levels = []
    for record in records:
        if record["level"] not in levels:
            levels.append(record["level"])
    if len(levels) > 1:
        levels.append("all")
    rows = []
    for level in levels:
        chosen = [record for record in records if level == "all" or record["level"] == level]
        correct = sum(1 for record in chosen if record["correct"])
        chances = [record["chance"] for record in chosen]
        chance = ""
        if None not in chances:
            chance = f"{sum(chances) / len(chances):.4f}"
        rows.append({
            "finished_at": finished_at,
            "model": model_name,
            "part": part,
            "level": level,
            "items": len(chosen),
            "correct": correct,
            "accuracy": f"{correct / len(chosen):.4f}",
            "chance": chance,
            "model_errors": sum(1 for record in chosen if record["model_error"]),
            "timeouts": sum(1 for record in chosen if record["timed_out"]),
            "mean_seconds": f"{sum(record['seconds'] for record in chosen) / len(chosen):.2f}",
        })
    return rows


def write_results(path: pathlib.Path, rows: list) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list) -> None:
    print(f"\n{'part':<8} {'level':<26} {'items':>6} {'correct':>8} {'accuracy':>9} {'chance':>7} {'errors':>7}")
    for row in rows:
        print(f"{row['part']:<8} {row['level']:<26} {row['items']:>6} {row['correct']:>8} {row['accuracy']:>9} "
              f"{row['chance']:>7} {row['model_errors']:>7}")


if __name__ == "__main__":
    raise SystemExit(main())
