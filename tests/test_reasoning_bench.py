"""Tests for the reasoning bench: sandbox, grading, generators and reference models.

Run: .tools/py/bin/python -m unittest tests.test_reasoning_bench
"""

import json
import pathlib
import random
import re
import sys
import tempfile
import unittest

TOOLS_FOLDER = pathlib.Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS_FOLDER))
import reasoning_bench  # noqa: E402
import reasoning_logic  # noqa: E402
import reasoning_recall  # noqa: E402
import reasoning_sandbox  # noqa: E402

SETTINGS = reasoning_bench.read_settings()
PERFECT_MODEL = TOOLS_FOLDER / "reasoning_models" / "perfect_model.py"
RANDOM_MODEL = TOOLS_FOLDER / "reasoning_models" / "random_model.py"
# A file that exists outside the sandbox: the sandbox must not see it.
OUTSIDE_FILE = pathlib.Path(__file__).resolve()
HOME_FILE_CANDIDATES = [".bashrc", ".zshrc", ".profile", ".config"]


def sandbox_settings(**changes) -> dict:
    settings = dict(SETTINGS["sandbox"])
    settings.update(changes)
    return settings


class SandboxTest(unittest.TestCase):
    def test_runs_a_correct_program(self):
        result = reasoning_sandbox.run_python("assert sum([1, 2, 3]) == 6\nprint('fine')", sandbox_settings())
        self.assertTrue(result.passed, result.output)
        self.assertIn("fine", result.output)

    def test_failing_program_does_not_pass(self):
        result = reasoning_sandbox.run_python("assert 1 == 2", sandbox_settings())
        self.assertFalse(result.passed)
        self.assertIn("AssertionError", result.output)

    def test_cannot_read_files_outside(self):
        self.assertTrue(OUTSIDE_FILE.exists())
        home = pathlib.Path.home()
        home_paths = [str(home / name) for name in HOME_FILE_CANDIDATES if (home / name).exists()]
        self.assertTrue(home_paths, "found no file in the home folder to test with")
        paths = [str(OUTSIDE_FILE), str(OUTSIDE_FILE.parent)] + home_paths
        program = (
            "import os\n"
            f"for path in {paths!r}:\n"
            "    assert not os.path.exists(path), path\n"
            "assert os.listdir('/home/sandbox') == []\n"
            "assert sorted(os.listdir('/home')) == ['sandbox']\n"
            "assert not os.path.exists('/mnt')\n"
        )
        result = reasoning_sandbox.run_python(program, sandbox_settings())
        self.assertTrue(result.passed, result.output)

    def test_cannot_write_to_the_system(self):
        program = (
            "for path in ['/usr/sandbox_test', '/etc/sandbox_test', '/sandbox_test']:\n"
            "    try:\n"
            "        open(path, 'w').write('x')\n"
            "    except OSError:\n"
            "        continue\n"
            "    raise SystemExit('wrote ' + path)\n"
            "open('/tmp/scratch', 'w').write('x')\n"
            "open('/home/sandbox/scratch', 'w').write('x')\n"
        )
        result = reasoning_sandbox.run_python(program, sandbox_settings())
        self.assertTrue(result.passed, result.output)

    def test_has_no_network(self):
        program = (
            "import socket\n"
            "assert [name for _, name in socket.if_nameindex()] == ['lo'], socket.if_nameindex()\n"
            "for address in [('1.1.1.1', 53), ('8.8.8.8', 443)]:\n"
            "    connection = socket.socket()\n"
            "    connection.settimeout(2)\n"
            "    try:\n"
            "        connection.connect(address)\n"
            "    except OSError:\n"
            "        continue\n"
            "    raise SystemExit('connected to ' + str(address))\n"
        )
        result = reasoning_sandbox.run_python(program, sandbox_settings())
        self.assertTrue(result.passed, result.output)

    def test_cpu_time_limit_stops_endless_loop(self):
        result = reasoning_sandbox.run_python("while True:\n    pass\n", sandbox_settings(cpu_seconds=1, wall_seconds=20))
        self.assertFalse(result.passed)
        self.assertFalse(result.timed_out, "the CPU limit should stop it before the wall-clock timeout")

    def test_memory_limit_stops_large_allocation(self):
        settings = sandbox_settings()
        program = f"block = bytearray({2 * settings['memory_megabytes']} * 1024 * 1024)\n"
        result = reasoning_sandbox.run_python(program, settings)
        self.assertFalse(result.passed)
        self.assertIn("MemoryError", result.output)

    def test_wall_clock_timeout_stops_sleeping_program(self):
        result = reasoning_sandbox.run_python("import time\ntime.sleep(60)\n", sandbox_settings(wall_seconds=1))
        self.assertTrue(result.timed_out)
        self.assertFalse(result.passed)

    def test_process_limit_stops_fork_bomb(self):
        settings = sandbox_settings()
        program = (
            "import os, time\n"
            "children = 0\n"
            "try:\n"
            "    while children < 10000:\n"
            "        if os.fork() == 0:\n"
            "            time.sleep(2)\n"
            "            os._exit(0)\n"
            "        children += 1\n"
            "except OSError:\n"
            "    print('children', children)\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit('no limit')\n"
        )
        result = reasoning_sandbox.run_python(program, settings)
        self.assertTrue(result.passed, result.output)
        children = int(re.search(r"children (\d+)", result.output).group(1))
        self.assertLessEqual(children, settings["extra_processes"])


class GradingTest(unittest.TestCase):
    def test_last_number_reads_commas_decimals_and_signs(self):
        self.assertEqual(reasoning_bench.last_number("first 3, then 1,250 dollars"), 1250)
        self.assertEqual(reasoning_bench.last_number("it is -7."), -7)
        self.assertEqual(reasoning_bench.last_number("costs $18.00"), 18)
        self.assertIsNone(reasoning_bench.last_number("no digits here"))

    def test_number_grading_uses_the_last_number(self):
        self.assertTrue(reasoning_bench.grade_number("16 - 3 - 4 = 9, 9 * 2 = 18", "18")[0])
        self.assertFalse(reasoning_bench.grade_number("18 or maybe 19", "18")[0])

    def test_name_grading_uses_the_last_person_named(self):
        choices = ["Ada", "Ben", "Cleo"]
        self.assertTrue(reasoning_bench.grade_name("Not Ada. It is ben.", "Ben", choices)[0])
        self.assertFalse(reasoning_bench.grade_name("Ben, no, Cleo", "Ben", choices)[0])
        self.assertFalse(reasoning_bench.grade_name("Benjamin", "Ben", choices)[0])

    def test_coding_program_accepts_whole_function_body_or_fence(self):
        item = {"entry_point": "add", "function_start": "def add(a, b):\n", "tests": "def check(f):\n    assert f(1, 2) == 3\n"}
        programs = [
            reasoning_bench.coding_program("def add(a, b):\n    return a + b\n", item),
            reasoning_bench.coding_program("    return a + b\n", item),
            reasoning_bench.coding_program("Here:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.", item),
        ]
        for program in programs:
            self.assertTrue(reasoning_sandbox.run_python(program, sandbox_settings()).passed, program)
        wrong = reasoning_bench.coding_program("    return a - b\n", item)
        self.assertFalse(reasoning_sandbox.run_python(wrong, sandbox_settings()).passed)


class LogicPuzzleTest(unittest.TestCase):
    def test_same_seed_gives_same_puzzles(self):
        self.assertEqual(reasoning_logic.make_logic_items(SETTINGS["logic"]),
                         reasoning_logic.make_logic_items(SETTINGS["logic"]))

    def test_chain_answers_are_right(self):
        generator = random.Random(1)
        for step_count in SETTINGS["logic"]["chain_step_levels"]:
            item = reasoning_logic.make_chain_item(generator, step_count, SETTINGS["logic"]["chain_instructions"])
            lines = item["prompt"].splitlines()
            statements = lines[1:-1]
            self.assertEqual(len(statements), step_count)
            values = {}
            for statement in statements:
                name, expression = statement.split("=")
                # Statements are "x=12", "x=a+b" or "x=a-7": evaluate them left to right.
                values[name] = eval(expression, {}, dict(values)) % 100
            asked = re.match(r"What is (\w)\?", lines[-1]).group(1)
            self.assertEqual(str(values[asked]), item["answer"])

    def test_ordering_answers_are_right(self):
        generator = random.Random(2)
        for people_count in SETTINGS["logic"]["ordering_people_levels"]:
            item = reasoning_logic.make_ordering_item(generator, people_count, SETTINGS["logic"])
            older_than = {}
            for line in item["prompt"].splitlines():
                match = re.match(r"(\w+) is (older|younger) than (\w+)\.", line)
                if not match:
                    continue
                first, relation, second = match.groups()
                if relation == "older":
                    older_than[first] = second
                else:
                    older_than[second] = first
            # The oldest is the one nobody is older than; follow the chain down.
            oldest = (set(older_than) - set(older_than.values())).pop()
            order = [oldest]
            while order[-1] in older_than:
                order.append(older_than[order[-1]])
            self.assertEqual(len(order), people_count)
            place = int(re.search(r"who is number (\d+)\?", item["prompt"]).group(1))
            self.assertEqual(order[place - 1], item["answer"])


class RecallProjectTest(unittest.TestCase):
    def setUp(self):
        self.settings = dict(SETTINGS["recall"])
        self.settings["project_bytes"] = 60_000

    def test_answers_follow_from_the_project_text(self):
        text, questions = reasoning_recall.make_recall_project(random.Random(3), self.settings)
        self.assertGreaterEqual(len(text), self.settings["project_bytes"])
        files = split_project(text)
        for question in questions:
            name, path = re.match(r"What is the value of (\w+) in (\S+)\?", question["question"]).groups()
            self.assertEqual(str(constant_value(files, path, name)), question["answer"], question)

    def test_facts_are_planted_near_the_chosen_depths(self):
        _, questions = reasoning_recall.make_recall_project(random.Random(4), self.settings)
        self.assertEqual(len(questions), 2 * len(self.settings["fact_depths"]))
        for question in questions:
            for planned, actual in zip(question["planned_depths"], question["depths"]):
                # Facts go into whole files, so a small test project lands less exactly.
                self.assertAlmostEqual(planned, actual, delta=0.03)


def split_project(text: str) -> dict:
    """Path to file content. re.split with a group gives [before, path, content, path, content, ...]."""
    pieces = re.split(r"^=== (\S+) ===\n", text, flags=re.MULTILINE)[1:]
    return dict(zip(pieces[0::2], pieces[1::2]))


def constant_value(files: dict, path: str, name: str) -> int:
    """A constant read from its module, or worked out from the note that defines it."""
    match = re.search(rf"^{name} = (\d+)$", files[path], flags=re.MULTILINE)
    if match:
        return int(match.group(1))
    rule_pattern = rf"The {name} of {re.escape(path)} is not written in that file: it is the (\w+) of (\S+) plus (\d+)\."
    for content in files.values():
        rule = re.search(rule_pattern, content)
        if rule:
            base_name, base_path, offset = rule.groups()
            return constant_value(files, base_path, base_name) + int(offset)
    raise AssertionError(f"{name} of {path} is neither defined nor given by a rule")


class ReferenceModelTest(unittest.TestCase):
    """The perfect model must score 100% and the random one near chance, on a small bench."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        bench_folder = pathlib.Path(cls.folder.name)
        logic_settings = dict(SETTINGS["logic"])
        logic_settings["chain_puzzles_per_level"] = 20
        logic_settings["ordering_puzzles_per_level"] = 5
        items = {
            "logic": reasoning_logic.make_logic_items(logic_settings),
            "maths": [{"id": "maths/0", "part": "maths", "level": "all", "prompt": "What is 1,000 + 250?",
                       "answer": "1250", "grading": "number"}],
            "coding": [{"id": "coding/0", "part": "coding", "level": "all",
                        "prompt": SETTINGS["coding"]["instructions"] + "\n\ndef double(x):\n",
                        "function_start": "def double(x):\n", "answer": "def double(x):\n    return 2 * x\n",
                        "tests": "def check(f):\n    assert f(4) == 8\n", "entry_point": "double", "grading": "code"}],
            "recall": [],
        }
        for part, part_items in items.items():
            (bench_folder / f"{part}.jsonl").write_text("".join(json.dumps(item) + "\n" for item in part_items))
        cls.items = [item for part in ["logic", "maths", "coding"] for item in reasoning_bench.load_items(bench_folder, part)]
        cls.bench_folder = bench_folder

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_perfect_model_scores_everything(self):
        command = [sys.executable, "-I", str(PERFECT_MODEL), str(self.bench_folder)]
        for item in self.items:
            record = reasoning_bench.answer_and_grade(command, item, SETTINGS)
            self.assertTrue(record["correct"], record)

    def test_random_model_scores_near_chance(self):
        command = [sys.executable, "-I", str(RANDOM_MODEL)]
        records = [reasoning_bench.answer_and_grade(command, item, SETTINGS) for item in self.items]
        for record in records:
            self.assertEqual(record["model_error"], "", record)
        chain_records = [record for record in records if record["level"].startswith("chain")]
        chain_correct = sum(1 for record in chain_records if record["correct"])
        # Chance is 1 in 100 per chain puzzle; 10 of 100 would be far above chance.
        self.assertLess(chain_correct, 10)
        coding_record = next(record for record in records if record["part"] == "coding")
        self.assertFalse(coding_record["correct"])

    def test_slow_model_and_its_children_are_stopped(self):
        settings = json.loads(json.dumps(SETTINGS))
        settings["runner"]["answer_seconds"] = 1
        # The shell starts a sleeping child, as pmm_chat_model starts pmm_chat.
        command = ["/bin/sh", "-c", "sleep 30 & wait"]
        record = reasoning_bench.answer_and_grade(command, self.items[0], settings)
        self.assertTrue(record["timed_out"])
        self.assertFalse(record["correct"])
        self.assertLess(record["seconds"], 10)

    def test_failing_model_is_recorded_as_an_error(self):
        command = [sys.executable, "-I", "-c", "import sys; sys.exit('broken')"]
        record = reasoning_bench.answer_and_grade(command, self.items[0], SETTINGS)
        self.assertIn("broken", record["model_error"])
        self.assertFalse(record["correct"])


if __name__ == "__main__":
    unittest.main()
