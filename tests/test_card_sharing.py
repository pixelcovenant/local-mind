"""Card sharing in tools/card_sharing.py: a living timed run pauses training,
an ended one does not, and a timed run refuses to start on a busy card."""

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import card_sharing  # noqa: E402
import train_supervisor  # noqa: E402

NO_WAIT_SECONDS = 0
FAKE_TRAINER_ID = 12345


class CardSharingTest(unittest.TestCase):
    def setUp(self):
        self.runtime_folder = tempfile.TemporaryDirectory()
        self.environment = mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": self.runtime_folder.name})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.runtime_folder.cleanup()

    def register(self, process_id: int) -> None:
        folder = card_sharing.timed_runs_folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / str(process_id)).write_text("timed run\n")

    def test_living_timed_run_pauses_training(self):
        timed = subprocess.Popen(["sleep", "30"])
        try:
            self.register(timed.pid)
            self.assertTrue(card_sharing.timed_run_active())
            settings = {"game_process_markers": []}
            huge_baseline_mib = 10**9
            self.assertFalse(train_supervisor.card_is_free(False, huge_baseline_mib, 400, settings))
        finally:
            timed.kill()
            timed.wait()

    def test_ended_timed_run_is_ignored(self):
        ended = subprocess.Popen(["true"])
        ended.wait()
        self.register(ended.pid)
        self.assertFalse(card_sharing.timed_run_active())

    def test_timed_run_registers_and_cleans_up(self):
        with mock.patch.object(card_sharing, "trainers_on_card", return_value=[]):
            with card_sharing.timed_run(NO_WAIT_SECONDS, NO_WAIT_SECONDS):
                marker = card_sharing.timed_runs_folder() / str(os.getpid())
                self.assertTrue(marker.exists())
        self.assertFalse(marker.exists())

    def test_timed_run_refuses_a_busy_card(self):
        with mock.patch.object(card_sharing, "trainers_on_card", return_value=[FAKE_TRAINER_ID]):
            with self.assertRaises(RuntimeError):
                with card_sharing.timed_run(NO_WAIT_SECONDS, NO_WAIT_SECONDS):
                    self.fail("a timed run must not start while another trainer holds the card")
        self.assertFalse((card_sharing.timed_runs_folder() / str(os.getpid())).exists())


if __name__ == "__main__":
    unittest.main()
