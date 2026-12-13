"""Multi-step logic puzzles for the reasoning bench (tools/make_reasoning_bench.py).

Two kinds, both generated from a seed so answers are exact and a fresh seed
gives puzzles no model can have memorised:
- chain: variables defined one after another with sums and differences
  modulo 100 (the generator of tools/make_puzzles.py), then one is asked;
- ordering: who-is-older facts about a group of people in a shuffled order,
  then a question about one place in the age order.
The level of a puzzle is its number of facts.
"""

import random

import make_puzzles

# Half the facts say "older", half "younger", so the order cannot be read off one word.
OLDER_PHRASING_SHARE = 0.5


def make_logic_items(settings: dict) -> list:
    """Every logic puzzle of the frozen set, level by level."""
    generator = random.Random(settings["seed"])
    items = []
    for step_count in settings["chain_step_levels"]:
        for number in range(settings["chain_puzzles_per_level"]):
            item = make_chain_item(generator, step_count, settings["chain_instructions"])
            item["id"] = f"logic/chain/{step_count}/{number}"
            items.append(item)
    for people_count in settings["ordering_people_levels"]:
        for number in range(settings["ordering_puzzles_per_level"]):
            item = make_ordering_item(generator, people_count, settings)
            item["id"] = f"logic/ordering/{people_count}/{number}"
            items.append(item)
    return items


def make_chain_item(generator: random.Random, step_count: int, instructions: str) -> dict:
    compact_prompt, answer, depth = make_puzzles.make_puzzle(generator, step_count)
    # make_puzzle writes "a=37;b=a+12;?b=": the statements, then the asked name.
    statement_text, asked_text = compact_prompt.rsplit(";?", 1)
    asked_name = asked_text.removesuffix("=")
    statements = statement_text.split(";")
    prompt = (instructions + "\n" + "\n".join(statements) + "\n"
              + f"What is {asked_name}? Answer with the number only.")
    return {
        "part": "logic",
        "level": f"chain {step_count} steps",
        "prompt": prompt,
        "answer": answer,
        "grading": "number",
        "chance": 1 / make_puzzles.MODULUS,
        "answer_depth": depth,
    }


def make_ordering_item(generator: random.Random, people_count: int, settings: dict) -> dict:
    # The sample's order is the age order, oldest first.
    people = generator.sample(settings["people_names"], people_count)
    facts = []
    for older, younger in zip(people, people[1:]):
        if generator.random() < OLDER_PHRASING_SHARE:
            facts.append(f"{older} is older than {younger}.")
        else:
            facts.append(f"{younger} is younger than {older}.")
    generator.shuffle(facts)
    place = generator.randint(1, people_count)
    prompt = (settings["ordering_instructions"] + "\n" + "\n".join(facts) + "\n"
              + f"Counting from the oldest (number 1), who is number {place}? Answer with the name only.")
    return {
        "part": "logic",
        "level": f"ordering {people_count - 1} steps",
        "prompt": prompt,
        "answer": people[place - 1],
        "grading": "name",
        "choices": sorted(people),
        "chance": 1 / people_count,
    }

