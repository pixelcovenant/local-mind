#!/usr/bin/env python3
"""Runs PMM training on the graphics card and keeps it running.

- Starts build/release/pmm_train with every setting from the run's own
  settings.json, copied from content/pmm.json when the run starts. A run
  keeps its settings when content/pmm.json changes later.
- Gives the graphics card back when another program needs it: if other
  programs use more graphics memory than when the supervisor started (plus
  a threshold), the trainer is asked to stop (it saves a checkpoint first),
  and it is started again once the card has been free for a while.
- Game mode (owner, 2026-12-13): while a game runs (a process whose command
  line contains one of the settings' game_process_markers, such as Steam's
  SteamLaunch), training is stopped and the card is left to the game; it
  resumes once the game has been closed for a while.
- Caps the trainer's graphics memory at the settings' graphics_memory_limit_mib
  (owner's budget, 3 GB, 2026-12-13) through LibTorch's allocator setting
  per_process_memory_fraction: past the cap the trainer gets an out-of-memory
  error instead of taking more of the card. That setting covers LibTorch's own
  allocations only, so the CUDA context (cuda_context_mib, measured about
  100 MiB on the 2060 on 2026-12-13) is subtracted first.
- Priority (owner, 2026-12-13): training runs above background programs, and
  drops to the lowest priority only while the owner is at the PC and other
  programs need the processor (tools/priority_mode.py).
- A file named PAUSE in the run folder pauses training until it is removed.
- Timed runs have the card to themselves (owner, 2026-12-13): while a contest
  run or speed test is registered (tools/card_sharing.py), training pauses.
- Restarts the trainer if it crashes, but gives up after repeated quick
  failures instead of looping forever.

Uses nvidia-smi (NVML, approved by the owner on 2026-12-12) to read
graphics memory use. Python standard library only.

Usage: python3 tools/train_supervisor.py data/prepared data/runs/pmm1
"""

import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import card_sharing
import priority_mode

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "pmm.json"
TRAINER_PATH = PROJECT_ROOT / "build" / "release" / "pmm_train"
STOP_WAIT_SECONDS = 300
REQUIRED_DATA_FILES = (
    "english_train.bin",
    "english_validation.bin",
    "conversation_train.bin",
    "conversation_validation.bin",
)

supervisor_stop_requested = False


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    data_folder = pathlib.Path(sys.argv[1]).resolve()
    run_folder = pathlib.Path(sys.argv[2]).resolve()
    run_folder.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_DATA_FILES:
        if not (data_folder / name).exists():
            print(f"Missing training file {data_folder / name}")
            return 1

    settings = load_run_settings(run_folder)
    supervisor_settings = settings["supervisor"]
    trainer_command = build_trainer_command(settings, data_folder, run_folder)
    trainer_environment = graphics_memory_limit_environment(
        supervisor_settings["graphics_memory_limit_mib"] - supervisor_settings["cuda_context_mib"])
    signal.signal(signal.SIGTERM, request_supervisor_stop)
    signal.signal(signal.SIGINT, request_supervisor_stop)

    log = EventLog(run_folder / "supervisor.txt")
    baseline_mib = other_programs_graphics_mib(trainer_pid=None)
    log.write(f"supervisor started; other programs use {baseline_mib} MiB of graphics memory (baseline)")
    return supervise(trainer_command, trainer_environment, run_folder, supervisor_settings, baseline_mib, log)


def load_run_settings(run_folder: pathlib.Path) -> dict:
    run_settings_path = run_folder / "settings.json"
    if not run_settings_path.exists():
        run_settings_path.write_text(SETTINGS_PATH.read_text())
    return json.loads(run_settings_path.read_text())


def build_trainer_command(settings: dict, data_folder: pathlib.Path, run_folder: pathlib.Path) -> list:
    command = [str(TRAINER_PATH)]
    for section in ("model", "training"):
        for name, value in settings[section].items():
            command += [f"--{name}", str(value)]
    command += ["--data_folder", str(data_folder), "--run_folder", str(run_folder), "--device", "cuda"]
    return command


def supervise(trainer_command: list, trainer_environment: dict, run_folder: pathlib.Path, settings: dict,
              baseline_mib: int, log) -> int:
    trainer = None
    started_at = 0.0
    quick_failures = 0
    paused_reason = None
    free_since = None
    threshold_mib = settings["other_program_threshold_mib"]
    priority = priority_mode.PriorityMode(settings["priority"], log)

    while not supervisor_stop_requested:
        priority.update()
        pause_file_present = (run_folder / "PAUSE").exists()

        if trainer is not None and trainer.poll() is not None:
            exit_code = trainer.returncode
            ran_seconds = time.monotonic() - started_at
            trainer = None
            if paused_reason is None:
                log.write(f"trainer exited with code {exit_code} after {ran_seconds:.0f} s")
                if ran_seconds < settings["quick_failure_seconds"]:
                    quick_failures += 1
                else:
                    quick_failures = 0
                if quick_failures >= settings["max_quick_failures"]:
                    log.write("trainer failed quickly too many times; giving up. See trainer_output.log")
                    return 1

        if trainer is not None:
            other_mib = other_programs_graphics_mib(trainer_pid=trainer.pid)
            game_marker = running_game_marker(settings["game_process_markers"])
            if pause_file_present:
                paused_reason = "PAUSE file present"
            elif card_sharing.timed_run_active():
                paused_reason = "a timed run has the graphics card"
            elif game_marker is not None:
                paused_reason = f"game mode: a game is running ({game_marker})"
            elif other_mib > baseline_mib + threshold_mib:
                paused_reason = f"another program needs the graphics card ({other_mib} MiB in use by others)"
            if paused_reason is not None:
                log.write(f"pausing training: {paused_reason}")
                stop_trainer(trainer, log)
                trainer = None
                free_since = None
        else:
            if paused_reason is None or card_is_free(pause_file_present, baseline_mib, threshold_mib, settings):
                if paused_reason is not None:
                    free_since = free_since or time.monotonic()
                    if time.monotonic() - free_since < settings["resume_after_idle_seconds"]:
                        time.sleep(settings["check_every_seconds"])
                        continue
                    log.write("graphics card is free again; resuming training")
                paused_reason = None
                free_since = None
                trainer = start_trainer(trainer_command, trainer_environment, run_folder)
                started_at = time.monotonic()
                log.write(f"trainer started (process {trainer.pid})")
            else:
                free_since = None

        time.sleep(settings["check_every_seconds"])

    if trainer is not None:
        log.write("supervisor asked to stop; stopping the trainer")
        stop_trainer(trainer, log)
    log.write("supervisor stopped")
    return 0


def card_is_free(pause_file_present: bool, baseline_mib: int, threshold_mib: int, settings: dict) -> bool:
    if pause_file_present:
        return False
    if card_sharing.timed_run_active():
        return False
    if running_game_marker(settings["game_process_markers"]) is not None:
        return False
    return other_programs_graphics_mib(trainer_pid=None) <= baseline_mib + threshold_mib // 2


def start_trainer(trainer_command: list, trainer_environment: dict, run_folder: pathlib.Path) -> subprocess.Popen:
    output = open(run_folder / "trainer_output.log", "a")
    return subprocess.Popen(trainer_command, stdout=output, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                            env=trainer_environment)


def graphics_memory_limit_environment(limit_mib: int) -> dict:
    """This process's environment plus the LibTorch setting that caps graphics memory at limit_mib."""
    total = run_nvidia_smi(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
    total_mib = int(total.splitlines()[0].strip())
    if limit_mib <= 0:
        raise ValueError("graphics_memory_limit_mib must be above zero")
    fraction = min(1.0, limit_mib / total_mib)
    environment = dict(os.environ)
    environment["PYTORCH_CUDA_ALLOC_CONF"] = f"per_process_memory_fraction:{fraction:.4f}"
    return environment


def stop_trainer(trainer: subprocess.Popen, log) -> None:
    trainer.send_signal(signal.SIGTERM)
    try:
        trainer.wait(timeout=STOP_WAIT_SECONDS)
        log.write(f"trainer stopped cleanly (code {trainer.returncode})")
    except subprocess.TimeoutExpired:
        trainer.kill()
        trainer.wait()
        log.write("trainer did not stop in time and was killed; it resumes from its last checkpoint")


def running_game_marker(markers: list):
    """The first game marker found in any running process's command line, or None."""
    for process_folder in pathlib.Path("/proc").iterdir():
        if not process_folder.name.isdigit():
            continue
        try:
            command_line = (process_folder / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            # The process ended while being read, or belongs to another user: neither is a game of ours.
            continue
        for marker in markers:
            if marker in command_line:
                return marker
    return None


def other_programs_graphics_mib(trainer_pid) -> int:
    """Graphics memory used by everything except the trainer, in MiB."""
    total = run_nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    total_mib = int(total.splitlines()[0].strip())
    if trainer_pid is None:
        return total_mib
    trainer_mib = 0
    apps = run_nvidia_smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    for line in apps.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(trainer_pid):
            trainer_mib = int(parts[1])
    return max(0, total_mib - trainer_mib)


def run_nvidia_smi(arguments: list) -> str:
    result = subprocess.run(["nvidia-smi"] + arguments, capture_output=True, text=True, check=True)
    return result.stdout


def request_supervisor_stop(signal_number, frame) -> None:
    global supervisor_stop_requested
    supervisor_stop_requested = True


class EventLog:
    def __init__(self, path: pathlib.Path):
        self.path = path

    def write(self, message: str) -> None:
        line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
        print(line, flush=True)
        with open(self.path, "a") as file:
            file.write(line + "\n")


if __name__ == "__main__":
    sys.exit(main())
