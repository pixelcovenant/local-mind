"""tools/priority_mode.py: the full/light decision, and that each mode is really
applied to a systemd user unit (weights and thread priority)."""

import json
import os
import pathlib
import subprocess
import sys
import time
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import priority_mode  # noqa: E402

SETTINGS = json.loads((PROJECT_ROOT / "content" / "pmm.json").read_text())["supervisor"]["priority"]
TEST_UNIT = "localmind-priority-test"


class SilentLog:
    def __init__(self):
        self.lines = []

    def write(self, message: str) -> None:
        self.lines.append(message)


def make_controller(settings: dict) -> priority_mode.PriorityMode:
    return priority_mode.PriorityMode(settings, SilentLog())


class DecisionTest(unittest.TestCase):
    def test_full_when_screen_locked_even_if_busy(self):
        controller = make_controller(SETTINGS)
        controller.mode = priority_mode.LIGHT
        self.assertEqual(controller.decide(True, 0.9), priority_mode.FULL)

    def test_light_when_present_and_others_busy(self):
        controller = make_controller(SETTINGS)
        self.assertEqual(controller.decide(False, SETTINGS["busy_other_programs_cpu_share"]), priority_mode.LIGHT)

    def test_full_when_present_and_quiet(self):
        controller = make_controller(SETTINGS)
        controller.mode = priority_mode.FULL
        self.assertEqual(controller.decide(False, 0.0), priority_mode.FULL)

    def test_stays_light_until_quiet_long_enough(self):
        settings = dict(SETTINGS, full_again_after_quiet_seconds=0.3)
        controller = make_controller(settings)
        controller.mode = priority_mode.LIGHT
        self.assertEqual(controller.decide(False, 0.0), priority_mode.LIGHT)
        time.sleep(0.4)
        self.assertEqual(controller.decide(False, 0.0), priority_mode.FULL)


class AppliedInUnitTest(unittest.TestCase):
    """Runs a small script inside its own systemd user unit and reads back what it applied."""

    def run_in_unit(self, mode: str) -> dict:
        script = (
            "import sys, json, os; sys.path.insert(0, sys.argv[1]); import priority_mode\n"
            "settings = json.loads(sys.argv[2])\n"
            "class Log:\n    def write(self, message): pass\n"
            "controller = priority_mode.PriorityMode(settings, Log())\n"
            "controller.apply_unit_weights(sys.argv[3]); controller.apply_thread_priority(sys.argv[3])\n"
            "import subprocess\n"
            "weights = subprocess.run(['systemctl', '--user', 'show', '-p', 'CPUWeight', '-p', 'IOWeight', '--value',\n"
            "                          controller.unit_name], capture_output=True, text=True, check=True).stdout.split()\n"
            "print(os.getpriority(os.PRIO_PROCESS, 0), weights[0], weights[1])\n"
        )
        result = subprocess.run(
            ["systemd-run", "--user", f"--unit={TEST_UNIT}", "--quiet", "--wait", "--pipe", "--collect",
             sys.executable, "-I", "-c", script, str(PROJECT_ROOT / "tools"), json.dumps(SETTINGS), mode],
            capture_output=True, text=True, check=True)
        nice, cpu_weight, io_weight = result.stdout.split()
        return {"nice": int(nice), "cpu_weight": int(cpu_weight), "io_weight": int(io_weight)}

    def test_light_mode_applied(self):
        applied = self.run_in_unit(priority_mode.LIGHT)
        self.assertEqual(applied, {"nice": SETTINGS["light_nice"], "cpu_weight": SETTINGS["light_cpu_weight"],
                                   "io_weight": SETTINGS["light_io_weight"]})

    def test_full_mode_applied(self):
        applied = self.run_in_unit(priority_mode.FULL)
        self.assertEqual(applied, {"nice": SETTINGS["full_nice"], "cpu_weight": SETTINGS["full_cpu_weight"],
                                   "io_weight": SETTINGS["full_io_weight"]})


class MeasurementTest(unittest.TestCase):
    def test_sees_other_programs_working(self):
        controller = make_controller(SETTINGS)
        busy_cores = max(1, os.cpu_count() // 2)
        workers = [subprocess.Popen([sys.executable, "-I", "-c", "while True: pass"]) for _ in range(busy_cores)]
        try:
            controller.other_programs_cpu_share()
            time.sleep(2)
            share = controller.other_programs_cpu_share()
        finally:
            for worker in workers:
                worker.kill()
                worker.wait()
        # This test process runs outside any training unit, so its workers count as "other programs".
        self.assertGreater(share, SETTINGS["busy_other_programs_cpu_share"])


if __name__ == "__main__":
    unittest.main()
