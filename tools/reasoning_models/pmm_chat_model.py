#!/usr/bin/env python3
"""The current PMM as a bench model: one prompt in on stdin, one reply out.

Starts build/release/pmm_chat on the CPU with the run's own model settings
(as tools/chat.py does) and the bench's chat settings, sends the prompt as one
chat message and prints the reply. pmm_chat reads one line per message, so the
prompt's line breaks become spaces.

Usage: python3 -I tools/reasoning_models/pmm_chat_model.py
"""

import json
import pathlib
import subprocess
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "reasoning_bench.json"
CHAT_PROGRAM = PROJECT_ROOT / "build" / "release" / "pmm_chat"
# pmm_chat prints "PMM: <reply>" and then a line of speed figures starting like this.
REPLY_START = "PMM: "
SPEED_LINE_START = "\n     ("


def main() -> int:
    chat_settings = json.loads(SETTINGS_PATH.read_text())["models"]["pmm_chat"]
    run_folder = PROJECT_ROOT / chat_settings["run_folder"]
    run_settings = json.loads((run_folder / "settings.json").read_text())
    command = [str(CHAT_PROGRAM)]
    for name, value in run_settings["model"].items():
        command += [f"--{name}", str(value)]
    options = dict(run_settings["chat"])
    options["temperature"] = chat_settings["temperature"]
    options["threads"] = chat_settings["threads"]
    for name, value in options.items():
        command += [f"--{name}", str(value)]
    command += ["--run_folder", str(run_folder)]

    message = " ".join(sys.stdin.buffer.read().decode("utf-8").splitlines())
    # The empty line after the message makes pmm_chat quit after its reply.
    completed = subprocess.run(command, input=(message + "\n\n").encode(), capture_output=True)
    output = completed.stdout.decode("utf-8", errors="replace")
    if completed.returncode != 0:
        print(f"pmm_chat exited with {completed.returncode}: {completed.stderr.decode(errors='replace')}", file=sys.stderr)
        return 1
    reply_start = output.rfind(REPLY_START)
    reply_end = output.rfind(SPEED_LINE_START)
    if reply_start < 0 or reply_end < reply_start:
        print(f"pmm_chat printed no reply:\n{output}", file=sys.stderr)
        return 1
    print(output[reply_start + len(REPLY_START):reply_end])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
