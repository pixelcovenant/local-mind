#!/usr/bin/env python3
"""Reference model that answers every bench prompt from the stored answers.

It proves the grading: tools/reasoning_bench.py must score it 100% on every
part. It reads a prompt on stdin and writes the stored answer (for coding, the
dataset's reference program). A prompt that is not in the bench is an error.

Usage: python3 -I tools/reasoning_models/perfect_model.py [bench folder]
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import reasoning_bench  # noqa: E402


def main() -> int:
    settings = reasoning_bench.read_settings()
    bench_folder = reasoning_bench.PROJECT_ROOT / settings["bench_folder"]
    if len(sys.argv) > 1:
        bench_folder = pathlib.Path(sys.argv[1])
    prompt = sys.stdin.buffer.read().decode("utf-8")
    for part in reasoning_bench.PARTS:
        for item in reasoning_bench.load_items(bench_folder, part):
            if item["prompt"] == prompt:
                print(item["answer"])
                return 0
    print("perfect_model: this prompt is not in the bench", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
