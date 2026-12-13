#!/usr/bin/env python3
"""Writes multi-step reasoning puzzles for testing the looped core.

Each puzzle defines variables one after another and then asks for one of
them, for example:

    a=37;b=a+12;c=b-40;d=c+a;?d=46

All arithmetic is modulo 100, so every value has one or two digits. A puzzle
gives no room to work things out in writing: the answer has to be computed
inside the model while it reads "?d=", so a puzzle whose answer depends on a
long chain of earlier steps needs more computation per byte. That is what
extra loop passes should provide (docs/EXPERIMENTS.md).

Output, in data/puzzles/ (the same file names the trainer reads):
  english_train.bin, conversation_train.bin            training puzzles
  english_validation.bin, conversation_validation.bin  held-back puzzles
  accuracy_test.tsv  held-back puzzles for pmm_puzzles (mind/puzzle_main.cpp):
                     prompt <tab> answer <tab> chain depth

Usage: python3 -I tools/make_puzzles.py
Python standard library only. The same seed always writes the same files.
"""

import pathlib
import random

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "puzzles"
SEED = 20261212
TRAINING_BYTES = 60_000_000
VALIDATION_BYTES = 1_000_000
ACCURACY_TEST_PUZZLES = 3000
MOST_STEPS = 10
MODULUS = 100
VARIABLE_NAMES = "abcdefghijklmnopqrstuvwxyz"
OPERATIONS = "+-"
# Share of operands that are earlier variables (the rest are plain numbers).
VARIABLE_OPERAND_SHARE = 0.7
# Share of variable operands that are the newest variable, and share of
# puzzles asking for the newest variable: both make long chains common.
NEWEST_VARIABLE_SHARE = 0.6
ASK_NEWEST_SHARE = 0.6


def main() -> int:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    training = random.Random(SEED)
    validation = random.Random(SEED + 1)
    accuracy = random.Random(SEED + 2)

    training_text = puzzle_text(training, TRAINING_BYTES)
    validation_text = puzzle_text(validation, VALIDATION_BYTES)
    for name in ("english", "conversation"):
        (OUTPUT_FOLDER / f"{name}_train.bin").write_bytes(training_text)
        (OUTPUT_FOLDER / f"{name}_validation.bin").write_bytes(validation_text)

    lines = []
    for _ in range(ACCURACY_TEST_PUZZLES):
        prompt, answer, depth = make_puzzle(accuracy)
        lines.append(f"{prompt}\t{answer}\t{depth}\n")
    (OUTPUT_FOLDER / "accuracy_test.tsv").write_text("".join(lines))
    print(f"Wrote {len(training_text):,} training bytes, {len(validation_text):,} validation bytes and "
          f"{ACCURACY_TEST_PUZZLES} accuracy puzzles to {OUTPUT_FOLDER}")
    return 0


def puzzle_text(generator: random.Random, byte_count: int) -> bytes:
    """Whole puzzles, one per line, until byte_count bytes are written."""
    parts = []
    written = 0
    while written < byte_count:
        prompt, answer, _ = make_puzzle(generator)
        line = f"{prompt}{answer}\n"
        parts.append(line)
        written += len(line)
    return "".join(parts).encode("ascii")


def make_puzzle(generator: random.Random, step_count: int = 0) -> tuple:
    """Returns (prompt ending in "?x=", answer, chain depth of the answer).

    step_count 0 picks a random number of steps up to MOST_STEPS (training);
    the reasoning bench (tools/reasoning_logic.py) sets it to make levels.
    """
    if step_count == 0:
        step_count = generator.randint(1, MOST_STEPS)
    names = generator.sample(VARIABLE_NAMES, step_count)
    values = {}
    depths = {}
    statements = []
    for name in names:
        if not values:
            value = generator.randrange(MODULUS)
            statements.append(f"{name}={value}")
            values[name] = value
            depths[name] = 1
            continue
        first, first_value, first_depth = pick_operand(generator, values, depths)
        second, second_value, second_depth = pick_operand(generator, values, depths)
        operation = generator.choice(OPERATIONS)
        if operation == "+":
            value = (first_value + second_value) % MODULUS
        else:
            value = (first_value - second_value) % MODULUS
        statements.append(f"{name}={first}{operation}{second}")
        values[name] = value
        depths[name] = 1 + max(first_depth, second_depth)
    if generator.random() < ASK_NEWEST_SHARE:
        asked = names[-1]
    else:
        asked = generator.choice(names)
    prompt = ";".join(statements) + f";?{asked}="
    return prompt, str(values[asked]), depths[asked]


def pick_operand(generator: random.Random, values: dict, depths: dict) -> tuple:
    """An earlier variable (with its value and depth) or a plain number (depth 0)."""
    if generator.random() < VARIABLE_OPERAND_SHARE:
        if generator.random() < NEWEST_VARIABLE_SHARE:
            name = list(values)[-1]
        else:
            name = generator.choice(list(values))
        return name, values[name], depths[name]
    number = generator.randrange(MODULUS)
    return str(number), number, 0


if __name__ == "__main__":
    raise SystemExit(main())
