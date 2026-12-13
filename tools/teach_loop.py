#!/usr/bin/env python3
"""Keeps the teachers writing chats, taking turns, until stopped.

Each round, every teacher in content/teacher_chats.json writes a batch of
chats (tools/generate_chats.py), and after each batch the conversation
training file is rebuilt (tools/prepare_teacher_chats.py). Training picks up
the new file the next time it restarts.

A teacher that cannot start for lack of RAM is skipped for now; if no
teacher could start in a round, the loop waits before trying again.

Runs as the localmind-teaching user service (tools/build.sh teach); stop it
with tools/build.sh stop-teaching.
Usage: python3 -I tools/teach_loop.py
"""

import datetime
import json
import pathlib
import signal
import subprocess
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "teacher_chats.json"
CHATS_FOLDER = PROJECT_ROOT / "data" / "teacher_chats"
PREPARED_FOLDER = PROJECT_ROOT / "data" / "prepared"
NOT_ENOUGH_MEMORY_EXIT_CODE = 3  # matches tools/generate_chats.py

stop_requested = False
running_batch = None


def main() -> int:
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while not stop_requested:
        settings = json.loads(SETTINGS_PATH.read_text())
        loop_settings = settings["teaching_loop"]
        any_teacher_ran = False
        for teacher, teacher_settings in settings["teachers"].items():
            if teacher == "about" or stop_requested:
                continue
            exit_code = run_batch(teacher, teacher_settings["model_file"], loop_settings["chats_per_batch"])
            if exit_code == NOT_ENOUGH_MEMORY_EXIT_CODE:
                log(f"{teacher}: not enough free RAM, skipped this round")
                continue
            if exit_code != 0:
                if stop_requested:
                    break
                log(f"{teacher}: batch failed with exit code {exit_code}; see its log")
                continue
            any_teacher_ran = True
            prepare_training_file()
        if not any_teacher_ran and not stop_requested:
            wait(loop_settings["wait_for_memory_seconds"])
    log("teaching loop stopped")
    return 0


def run_batch(teacher: str, model_file: str, chat_count: int) -> int:
    global running_batch
    day = datetime.date.today().isoformat()
    output = CHATS_FOLDER / teacher / f"bulk_{day}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"{teacher}: writing {chat_count} chats to {output.name}")
    with open(output.with_suffix(".log"), "a") as batch_log:
        running_batch = subprocess.Popen(
            [sys.executable, "-I", "tools/generate_chats.py", teacher, model_file, str(chat_count), str(output)],
            cwd=PROJECT_ROOT, stdout=batch_log, stderr=subprocess.STDOUT)
        exit_code = running_batch.wait()
    running_batch = None
    return exit_code


def prepare_training_file() -> None:
    result = subprocess.run([sys.executable, "-I", "tools/prepare_teacher_chats.py", str(CHATS_FOLDER), str(PREPARED_FOLDER)],
                            cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"prepare_teacher_chats.py failed:\n{result.stdout}{result.stderr}")
    log(result.stdout.strip().replace("\n", "; "))


def wait(seconds: int) -> None:
    log(f"no teacher could start; waiting {seconds} s for free RAM")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not stop_requested:
        time.sleep(1)


def request_stop(signal_number, frame) -> None:
    global stop_requested
    stop_requested = True
    # The batch stops its teacher server itself when asked to stop.
    if running_batch is not None:
        running_batch.terminate()


def log(message: str) -> None:
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
