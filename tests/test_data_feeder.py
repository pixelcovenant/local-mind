import json
import pathlib
import random
import sys
import tempfile
import unittest
import unittest.mock

import pyarrow
import pyarrow.parquet

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import data_feeder  # noqa: E402

SETTINGS = json.loads(data_feeder.SETTINGS_PATH.read_text(encoding="utf-8"))
CODE_DATASET = {
    "name": "test/code",
    "format": "code",
    "licences_kept": ["mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"],
    "header_template": "{language} file {path} from {repository}\n",
}
WEB_DATASET = {"name": "test/web", "format": "text", "text_column": "text", "date_column": "dump",
               "latest_date_kept": "CC-MAIN-2022-49"}
GSM8K_DATASET = {"name": "test/gsm8k", "format": "question_answer",
                 "template": "Question: {question}\n\nWorked answer:\n{working}\n\nThe answer is {final_answer}."}


def code_row(licence: str) -> dict:
    return {"code": "print(1)\r\n", "repository": "someone/project", "path": "src/main.py",
            "language": "Python", "licence": licence}


class LicenceFilterTest(unittest.TestCase):
    def test_permissive_licences_are_kept_with_a_header(self):
        for licence in ("mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"):
            document = data_feeder.format_document(CODE_DATASET, code_row(licence))
            self.assertEqual(document, b"Python file src/main.py from someone/project\nprint(1)\x00")

    def test_other_licences_are_left_out(self):
        for licence in ("gpl-3.0", "agpl-3.0", "lgpl-2.1", "mpl-2.0", "unlicense", "", None):
            self.assertIsNone(data_feeder.format_document(CODE_DATASET, code_row(licence)))

    def test_settings_keep_only_the_owner_permitted_code_licences(self):
        code_source = [source for source in SETTINGS["sources"] if source["name"] == "code"][0]
        licences = set(code_source["datasets"][0]["licences_kept"])
        self.assertEqual(licences, {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"})


class FormatTest(unittest.TestCase):
    def test_web_text_after_the_cutoff_is_left_out(self):
        self.assertIsNotNone(data_feeder.format_document(WEB_DATASET, {"text": "old", "date": "CC-MAIN-2022-49"}))
        self.assertIsNone(data_feeder.format_document(WEB_DATASET, {"text": "new", "date": "CC-MAIN-2023-06"}))

    def test_control_bytes_are_removed(self):
        document = data_feeder.format_document(WEB_DATASET, {"text": "a\x00b\x01c\x02d\x03e", "date": "CC-MAIN-2013-20"})
        self.assertEqual(document, b"abcde\x00")

    def test_empty_text_is_left_out(self):
        self.assertIsNone(data_feeder.format_document(WEB_DATASET, {"text": " \n\x00 ", "date": "CC-MAIN-2013-20"}))

    def test_gsm8k_becomes_question_then_worked_answer(self):
        row = {"question": "Tom has 2 apples and buys 3. How many?",
               "answer": "He has 2+3=<<2+3=5>>5 apples.\n#### 5"}
        document = data_feeder.format_document(GSM8K_DATASET, row)
        self.assertEqual(document.decode("utf-8"),
                         "Question: Tom has 2 apples and buys 3. How many?\n\nWorked answer:\n"
                         "He has 2+3=5 apples.\n\nThe answer is 5.\x00")

    def test_gsm8k_answer_without_final_mark_is_an_error(self):
        with self.assertRaises(ValueError):
            data_feeder.format_document(GSM8K_DATASET, {"question": "q", "answer": "no mark"})


class MixingTest(unittest.TestCase):
    """Builds a chunk from small local parquet files, without downloading."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.temporary.name)
        self.settings = {
            "feeder_folder": str(root / "feeder"), "prepared_folder": str(root / "prepared"),
            "installed_training_file": "english_train.bin", "validation_file": "mixed_validation.bin",
            "shuffle_seed": 7, "disk_budget_gigabytes": 1.0,
            "minimum_available_memory_gigabytes": 0.0, "memory_wait_seconds": 0,
            "sources": [
                {"name": "web", "share": 0.65, "datasets": [WEB_DATASET]},
                {"name": "code", "share": 0.25, "datasets": [CODE_DATASET]},
                {"name": "maths", "share": 0.10, "datasets": [GSM8K_DATASET]},
            ],
        }
        self.paths = data_feeder.FeederPaths(self.settings)
        self.listings = FakeListings(self.paths)
        self.write_parquet(WEB_DATASET, "web_0.parquet", {
            "text": [f"web page {index} " + "w" * random.Random(index).randint(50, 150) for index in range(4000)],
            "dump": ["CC-MAIN-2020-10"] * 4000})
        self.write_parquet(WEB_DATASET, "web_1.parquet", {"text": ["unused"], "dump": ["CC-MAIN-2020-10"]})
        self.write_parquet(CODE_DATASET, "code_0.parquet", {
            "code": ["x = 1\n" * 20] * 3000, "repo_name": ["a/b"] * 3000, "path": ["x.py"] * 3000,
            "language": ["Python"] * 3000, "license": ["mit", "gpl-3.0"] * 1500})
        self.write_parquet(GSM8K_DATASET, "maths_0.parquet", {
            "question": ["What is 1+1?"] * 200, "answer": ["1+1=<<1+1=2>>2\n#### 2"] * 200})
        self.write_parquet(GSM8K_DATASET, "maths_1.parquet", {
            "question": ["What is 2+2?"] * 2000, "answer": ["2+2=<<2+2=4>>4\n#### 4"] * 2000})
        self.state = data_feeder.load_state(self.paths.state, self.settings)
        self.state["validation"] = {"bytes": 0, "source_bytes": {}, "reserved_files": [
            {"dataset": "test/web", "path": "web_1.parquet"}]}

    def tearDown(self):
        self.temporary.cleanup()

    def write_parquet(self, dataset: dict, file_name: str, columns: dict):
        folder = self.paths.downloads / dataset["name"].replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name
        pyarrow.parquet.write_table(pyarrow.table(columns), path, row_group_size=100)
        self.listings.add(dataset["name"], file_name, path.stat().st_size)

    def build(self, chunk_bytes: int) -> dict:
        self.paths.chunks.mkdir(parents=True, exist_ok=True)
        self.state = data_feeder.build_chunk(self.settings, self.paths, self.state, self.listings, chunk_bytes)
        return self.state["chunks"][-1]

    def test_chunk_has_the_configured_shares(self):
        chunk = self.build(100_000)
        shares = {name: count / chunk["bytes"] for name, count in chunk["source_bytes"].items()}
        self.assertAlmostEqual(shares["web"], 0.65, delta=0.02)
        self.assertAlmostEqual(shares["code"], 0.25, delta=0.02)
        self.assertAlmostEqual(shares["maths"], 0.10, delta=0.02)
        data = (self.paths.chunks / chunk["name"]).read_bytes()
        self.assertEqual(len(data), chunk["bytes"])
        self.assertEqual(data.count(b"\x00"), chunk["documents"])
        self.assertNotIn(b"GPL", data)

    def test_documents_are_shuffled_between_sources(self):
        chunk = self.build(100_000)
        documents = (self.paths.chunks / chunk["name"]).read_bytes().split(b"\x00")[:-1]
        first_hundred_kinds = {document[:3] for document in documents[:100]}
        self.assertGreater(len(first_hundred_kinds), 1)

    def test_next_chunk_continues_without_repeating_documents(self):
        first = self.build(50_000)
        second = self.build(50_000)
        first_documents = set((self.paths.chunks / first["name"]).read_bytes().split(b"\x00"))
        second_web = [document for document in (self.paths.chunks / second["name"]).read_bytes().split(b"\x00")
                      if document.startswith(b"web page")]
        self.assertTrue(second_web)
        self.assertFalse(first_documents.intersection(second_web))

    def test_finished_file_is_deleted_and_never_reopened(self):
        self.build(200_000)
        maths_state = self.state["sources"]["maths"]
        self.assertEqual(maths_state["finished_files"], [{"dataset": "test/gsm8k", "path": "maths_0.parquet"}])
        self.assertFalse((self.paths.downloads / "test__gsm8k" / "maths_0.parquet").exists())
        self.assertEqual(maths_state["current"]["path"], "maths_1.parquet")
        chunk = self.build(200_000)
        self.assertNotIn(b"1+1", (self.paths.chunks / chunk["name"]).read_bytes())
        self.assertEqual(chunk["files_read"][-1], {"dataset": "test/gsm8k", "path": "maths_1.parquet"})

    def test_reserved_validation_file_is_never_used_for_training(self):
        self.build(500_000)
        with self.assertRaises(RuntimeError):
            self.build(500_000)
        web_files = [entry["path"] for entry in self.state["sources"]["web"]["finished_files"]]
        self.assertNotIn("web_1.parquet", web_files)


class StateFileTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.state_path = pathlib.Path(self.temporary.name) / "feeder" / "state.json"

    def tearDown(self):
        self.temporary.cleanup()

    def test_new_state_has_every_source(self):
        state = data_feeder.load_state(self.state_path, SETTINGS)
        self.assertEqual(set(state["sources"]), {source["name"] for source in SETTINGS["sources"]})
        self.assertIsNone(state["validation"])

    def test_saved_state_loads_back_unchanged(self):
        state = data_feeder.load_state(self.state_path, SETTINGS)
        state["sources"]["code"]["current"] = {"dataset": "d", "path": "p", "order_position": 3, "next_row": 17}
        state["sources"]["code"]["finished_files"].append({"dataset": "d", "path": "old"})
        data_feeder.save_state(self.state_path, state)
        self.assertEqual(data_feeder.load_state(self.state_path, SETTINGS), state)
        self.assertFalse(self.state_path.with_name("state.json.partial").exists())

    def test_wrong_version_is_refused(self):
        state = data_feeder.empty_state()
        state["version"] = data_feeder.STATE_VERSION + 1
        data_feeder.save_state(self.state_path, state)
        with self.assertRaises(RuntimeError):
            data_feeder.load_state(self.state_path, SETTINGS)

    def test_row_group_order_is_fixed_per_file(self):
        first = data_feeder.row_group_order(1, "dataset", "file.parquet", 50)
        again = data_feeder.row_group_order(1, "dataset", "file.parquet", 50)
        other = data_feeder.row_group_order(1, "dataset", "other.parquet", 50)
        self.assertEqual(first, again)
        self.assertEqual(sorted(first), list(range(50)))
        self.assertNotEqual(first, other)


class InstallTest(unittest.TestCase):
    """Install and delete in a temporary folder; systemctl is not asked."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.temporary.name)
        self.settings = {"feeder_folder": str(root / "feeder"), "prepared_folder": str(root / "prepared"),
                         "installed_training_file": "english_train.bin", "validation_file": "mixed_validation.bin",
                         "training_service": "test-service", "sources": []}
        self.paths = data_feeder.FeederPaths(self.settings)
        self.paths.chunks.mkdir(parents=True)
        self.paths.prepared.mkdir(parents=True)
        self.state = data_feeder.load_state(self.paths.state, self.settings)
        for number, content in ((1, b"first\x00"), (2, b"second chunk\x00")):
            name = f"chunk_{number:04d}.bin"
            (self.paths.chunks / name).write_bytes(content)
            self.state["chunks"].append({"name": name, "status": "ready", "bytes": len(content)})

    def tearDown(self):
        self.temporary.cleanup()

    def install(self, replace_original: bool = False, training_running: bool = False):
        with unittest.mock.patch.object(data_feeder, "is_training_running", return_value=training_running):
            data_feeder.install_next_chunk(self.settings, self.paths, self.state, replace_original)
        self.state = data_feeder.load_state(self.paths.state, self.settings)

    def statuses(self) -> list:
        return [chunk["status"] for chunk in self.state["chunks"]]

    def test_refuses_while_training_runs(self):
        with self.assertRaises(RuntimeError):
            self.install(training_running=True)
        self.assertTrue((self.paths.chunks / "chunk_0001.bin").exists())

    def test_refuses_to_replace_a_file_the_feeder_did_not_make(self):
        self.paths.installed_training_file.write_bytes(b"PG-19 books")
        with self.assertRaises(RuntimeError):
            self.install()
        self.assertEqual(self.paths.installed_training_file.read_bytes(), b"PG-19 books")
        self.install(replace_original=True)
        self.assertEqual(self.paths.installed_training_file.read_bytes(), b"first\x00")

    def test_next_install_replaces_the_used_chunk(self):
        self.install()
        self.assertEqual(self.statuses(), ["installed", "ready"])
        self.install()
        self.assertEqual(self.statuses(), ["used", "installed"])
        self.assertEqual(self.paths.installed_training_file.read_bytes(), b"second chunk\x00")
        self.assertEqual(list(self.paths.chunks.iterdir()), [])
        self.assertEqual([path.name for path in self.paths.prepared.iterdir()], ["english_train.bin"])

    def test_delete_removes_only_ready_chunks(self):
        self.install()
        with self.assertRaises(RuntimeError):
            data_feeder.delete_ready_chunk(self.paths, self.state, "chunk_0001.bin")
        data_feeder.delete_ready_chunk(self.paths, self.state, "chunk_0002.bin")
        self.assertFalse((self.paths.chunks / "chunk_0002.bin").exists())


class FakeListings:
    """Stands in for DatasetListings with files already in the download folder."""

    def __init__(self, paths):
        self.paths = paths
        self.files_by_dataset = {}

    def add(self, dataset_name: str, file_name: str, size: int):
        self.files_by_dataset.setdefault(dataset_name, []).append({"path": file_name, "size": size, "sha256": ""})

    def training_files(self, dataset: dict) -> list:
        return self.files_by_dataset[dataset["name"]]

    def entry(self, dataset: dict, path: str) -> dict:
        return [entry for entry in self.files_by_dataset[dataset["name"]] if entry["path"] == path][0]


if __name__ == "__main__":
    unittest.main()
