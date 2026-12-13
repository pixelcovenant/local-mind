#!/usr/bin/env python3
"""Chat with the newest PMM checkpoint in the terminal.

Usage: python3 tools/chat.py [run folder, default data/runs/pmm1]
Runs on the CPU by default (content/pmm.json, "chat"), so it can be used
while training has the graphics card.
"""

import json
import os
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_RUN_FOLDER = PROJECT_ROOT / "data" / "runs" / "pmm1"


def main() -> int:
    run_folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_FOLDER
    # A run keeps the settings it was started with (tools/train_supervisor.py).
    run_settings_path = run_folder / "settings.json"
    if not run_settings_path.exists():
        print(f"{run_settings_path} is missing: this run was not started by tools/train_supervisor.py")
        return 1
    settings = json.loads(run_settings_path.read_text())
    command = [str(PROJECT_ROOT / "build" / "release" / "pmm_chat")]
    for name, value in settings["model"].items():
        command += [f"--{name}", str(value)]
    for name, value in settings["chat"].items():
        command += [f"--{name}", str(value)]
    command += ["--run_folder", str(run_folder)]
    os.execv(command[0], command)
    return 1


if __name__ == "__main__":
    sys.exit(main())
