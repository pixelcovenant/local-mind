"""Long-project recall for the reasoning bench (tools/make_reasoning_bench.py).

A project is a few hundred KB of generated files: code-like modules full of
constants and small functions, and note files. Facts are then planted at
chosen depths (the share of the project that comes before the fact):
- one hop: a constant written into one module, asked back exactly;
- two hops: a rule "the X of module A is the Y of module B plus k", planted at
  one depth, and module B's Y planted at another. The answer needs both.
The filler defines the same constant names in many other modules with other
values, so a question can only be answered from the right module.
"""

import random

FILE_HEADER = "=== {path} ==="
ONE_HOP = "1 hop"
TWO_HOPS = "2 hops"


def make_recall_project(generator: random.Random, settings: dict) -> tuple:
    """Returns (project text, questions). Each question has its answer and depths."""
    files = make_filler_files(generator, settings)
    reserved = set()
    plantings = []
    for depth in settings["fact_depths"]:
        plantings.append(plant_one_hop_fact(generator, files, reserved, depth, settings))
    for depth in settings["fact_depths"]:
        other_depths = [other for other in settings["fact_depths"] if other != depth]
        base_depth = generator.choice(other_depths)
        plantings.append(plant_two_hop_fact(generator, files, reserved, depth, base_depth, settings))

    text, file_starts = render_project(files)
    questions = []
    for planting in plantings:
        depths = [planted_depth(text, file_starts, files, file_index, line) for file_index, line in planting["lines"]]
        questions.append({
            "level": planting["level"],
            "question": planting["question"],
            "answer": str(planting["answer"]),
            "planned_depths": planting["planned_depths"],
            "depths": [round(depth, 4) for depth in depths],
        })
    return text, questions


def make_filler_files(generator: random.Random, settings: dict) -> list:
    """Code and note files in project order, until the project is large enough."""
    module_names = [f"{adjective}_{noun}" for adjective in settings["module_adjectives"] for noun in settings["module_nouns"]]
    generator.shuffle(module_names)
    files = []
    project_bytes = 0
    note_count = 0
    while project_bytes < settings["project_bytes"]:
        if generator.random() < settings["note_file_share"]:
            note_count += 1
            file = make_note_file(generator, f"notes/note_{note_count:04d}.md", module_names, settings)
        else:
            if len(files) - note_count >= len(module_names):
                raise ValueError("recall project ran out of module names: add adjectives or nouns, or lower project_bytes")
            module = module_names[len(files) - note_count]
            file = make_code_file(generator, module, module_names, settings)
        files.append(file)
        project_bytes += sum(len(line) + 1 for line in file["lines"]) + len(FILE_HEADER.format(path=file["path"])) + 1
    return files


def make_code_file(generator: random.Random, module: str, module_names: list, settings: dict) -> dict:
    noun = module.split("_", 1)[1]
    lines = [f'"""{module.replace("_", " ").capitalize()}: the {noun} part of the project."""']
    imported = generator.sample(module_names, 2)
    lines += [f"import {name}" for name in imported]
    lines.append("")
    constant_count = generator.randint(settings["filler_constants_per_file_low"], settings["filler_constants_per_file_high"])
    constants = generator.sample(settings["constant_names"], constant_count)
    for name in constants:
        lines.append(f"{name} = {generator.randint(settings['value_low'], settings['value_high'])}")
    constant_insert_index = len(lines)
    function_count = generator.randint(settings["filler_functions_per_file_low"], settings["filler_functions_per_file_high"])
    for _ in range(function_count):
        lines += make_function_lines(generator, constants, imported, settings)
    return {
        "path": f"src/{module}.py",
        "is_code": True,
        "lines": lines,
        "constants": set(constants),
        "constant_insert_index": constant_insert_index,
    }


def make_function_lines(generator: random.Random, constants: list, imported: list, settings: dict) -> list:
    verb = generator.choice(settings["function_verbs"])
    first, second, result = generator.sample(settings["variable_names"], 3)
    other_verb = generator.choice(settings["function_verbs"])
    return [
        "",
        f"def {verb}_{first}({first}, {second}):",
        f"    {result} = {first} + {generator.choice(constants)}",
        f"    if {result} > {generator.randint(settings['value_low'], settings['value_high'])}:",
        f"        return {generator.choice(imported)}.{other_verb}_{second}({result})",
        f"    return {result}",
    ]


def make_note_file(generator: random.Random, path: str, module_names: list, settings: dict) -> dict:
    sentence_count = generator.randint(settings["note_sentences_low"], settings["note_sentences_high"])
    lines = []
    for _ in range(sentence_count):
        lines.append(f"{generator.choice(settings['note_subjects'])} {generator.choice(settings['note_verbs'])} "
                     f"{generator.choice(module_names)} {generator.choice(settings['note_endings'])}")
    return {"path": path, "is_code": False, "lines": lines, "constants": set(), "constant_insert_index": 0}


def plant_one_hop_fact(generator: random.Random, files: list, reserved: set, depth: float, settings: dict) -> dict:
    file_index = nearest_code_file(files, depth)
    file = files[file_index]
    name = unused_constant_name(generator, file, reserved, settings)
    value = generator.randint(settings["value_low"], settings["value_high"])
    line = insert_constant(file, name, value)
    return {
        "level": ONE_HOP,
        "question": f"What is the value of {name} in {file['path']}?",
        "answer": value,
        "planned_depths": [depth],
        "lines": [(file_index, line)],
    }


def plant_two_hop_fact(generator: random.Random, files: list, reserved: set, rule_depth: float, base_depth: float,
                       settings: dict) -> dict:
    base_index = nearest_code_file(files, base_depth)
    base_file = files[base_index]
    base_name = unused_constant_name(generator, base_file, reserved, settings)
    base_value = generator.randint(settings["value_low"], settings["value_high"])
    base_line = insert_constant(base_file, base_name, base_value)

    # The asked module is any other code file that does not define the asked name.
    code_indexes = [index for index, file in enumerate(files) if file["is_code"] and index != base_index]
    target_file = files[generator.choice(code_indexes)]
    target_name = unused_constant_name(generator, target_file, reserved, settings)
    offset = generator.randint(settings["offset_low"], settings["offset_high"])
    rule = (f"The {target_name} of {target_file['path']} is not written in that file: it is the {base_name} "
            f"of {base_file['path']} plus {offset}.")

    rule_index = nearest_file(files, rule_depth)
    rule_file = files[rule_index]
    if rule_file["is_code"]:
        rule = "# Note: " + rule
    rule_file["lines"].insert(len(rule_file["lines"]) // 2, rule)
    return {
        "level": TWO_HOPS,
        "question": f"What is the value of {target_name} in {target_file['path']}?",
        "answer": base_value + offset,
        "planned_depths": [rule_depth, base_depth],
        "lines": [(rule_index, rule), (base_index, base_line)],
    }


def unused_constant_name(generator: random.Random, file: dict, reserved: set, settings: dict) -> str:
    """A constant name the file neither defines nor has had planted, reserved from now on."""
    candidates = [name for name in settings["constant_names"]
                  if name not in file["constants"] and (file["path"], name) not in reserved]
    if not candidates:
        raise ValueError(f"no unused constant name left in {file['path']}: add constant_names")
    name = generator.choice(candidates)
    reserved.add((file["path"], name))
    return name


def insert_constant(file: dict, name: str, value: int) -> str:
    line = f"{name} = {value}"
    file["lines"].insert(file["constant_insert_index"], line)
    file["constant_insert_index"] += 1
    file["constants"].add(name)
    return line


def file_start_shares(files: list) -> list:
    """Where each file starts, as a share of the whole project."""
    sizes = [sum(len(line) + 1 for line in file["lines"]) for file in files]
    total = sum(sizes)
    starts = []
    position = 0
    for size in sizes:
        starts.append(position / total)
        position += size
    return starts


def nearest_file(files: list, depth: float) -> int:
    starts = file_start_shares(files)
    return min(range(len(files)), key=lambda index: abs(starts[index] - depth))


def nearest_code_file(files: list, depth: float) -> int:
    starts = file_start_shares(files)
    code_indexes = [index for index, file in enumerate(files) if file["is_code"]]
    return min(code_indexes, key=lambda index: abs(starts[index] - depth))


def render_project(files: list) -> tuple:
    """The project text and the offset where each file's lines start."""
    parts = []
    file_starts = []
    position = 0
    for file in files:
        header = FILE_HEADER.format(path=file["path"]) + "\n"
        body = "".join(line + "\n" for line in file["lines"])
        file_starts.append(position + len(header))
        parts.append(header + body)
        position += len(header) + len(body)
    return "".join(parts), file_starts


def planted_depth(text: str, file_starts: list, files: list, file_index: int, line: str) -> float:
    """Share of the project before a planted line (the line is unique in its file)."""
    lines = files[file_index]["lines"]
    line_index = lines.index(line)
    offset = file_starts[file_index] + sum(len(earlier) + 1 for earlier in lines[:line_index])
    return offset / len(text)
