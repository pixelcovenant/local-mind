"""Game mode in tools/train_supervisor.py: a running game is found by its
command line, and nothing is found when no game runs."""

import pathlib
import subprocess
import sys
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import train_supervisor  # noqa: E402

# Built at run time so the marker never appears in this test's own command line.
FAKE_GAME_MARKER = "FakeGame" + "ForGameModeTest"
STARTUP_WAIT_SECONDS = 0.5


class GameModeTest(unittest.TestCase):
    def test_finds_a_running_game(self):
        game = subprocess.Popen(["bash", "-c", f"exec -a {FAKE_GAME_MARKER} sleep 30"])
        try:
            time.sleep(STARTUP_WAIT_SECONDS)
            self.assertEqual(train_supervisor.running_game_marker([FAKE_GAME_MARKER]), FAKE_GAME_MARKER)
        finally:
            game.kill()
            game.wait()

    def test_finds_nothing_without_a_game(self):
        self.assertIsNone(train_supervisor.running_game_marker([FAKE_GAME_MARKER]))

    def test_card_is_not_free_while_a_game_runs(self):
        game = subprocess.Popen(["bash", "-c", f"exec -a {FAKE_GAME_MARKER} sleep 30"])
        try:
            time.sleep(STARTUP_WAIT_SECONDS)
            settings = {"game_process_markers": [FAKE_GAME_MARKER]}
            huge_baseline_mib = 10**9
            self.assertFalse(train_supervisor.card_is_free(False, huge_baseline_mib, 400, settings))
        finally:
            game.kill()
            game.wait()


if __name__ == "__main__":
    unittest.main()
