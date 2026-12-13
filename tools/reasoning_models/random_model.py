#!/usr/bin/env python3
"""Reference model that guesses at random, to show the bench's chance level.

For a coding prompt it writes a function body that returns nothing; for a
who-question it names a random person from the puzzle; otherwise it writes a
random whole number in the range set in content/reasoning_bench.json. The
guess is seeded by the prompt, so the same prompt always gets the same guess.

Usage: python3 -I tools/reasoning_models/random_model.py
"""

import hashlib
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import reasoning_bench  # noqa: E402

NAME_QUESTION_MARK = "Answer with the name only."
EMPTY_FUNCTION_BODY = "    return None\n"


def main() -> int:
    settings = reasoning_bench.read_settings()
    random_settings = settings["models"]["random"]
    prompt = sys.stdin.buffer.read().decode("utf-8")
    prompt_digest = hashlib.sha256(prompt.encode()).hexdigest()
    generator = random.Random(f"{random_settings['seed']}:{prompt_digest}")

    if prompt.startswith(settings["coding"]["instructions"]):
        print(EMPTY_FUNCTION_BODY, end="")
        return 0
    if NAME_QUESTION_MARK in prompt:
        print(generator.choice(people_in_prompt(prompt, settings["logic"]["people_names"])))
        return 0
    print(generator.randint(random_settings["number_low"], random_settings["number_high"]))
    return 0


def people_in_prompt(prompt: str, people_names: list) -> list:
    people = [name for name in people_names if re.search(rf"\b{name}\b", prompt)]
    if not people:
        raise ValueError("a who-question with no known person in it")
    return people


if __name__ == "__main__":
    raise SystemExit(main())
