"""Who gets the graphics card (owner's rule, 2026-12-13).

Timed runs (contest runs and speed tests, whose scores depend on how much
they train in a fixed time) have the card to themselves. Untimed training,
such as the early core training under tools/train_supervisor.py, pauses
while any timed run is registered, then carries on.

A timed run registers itself with a file named after its process id in a
folder outside any git checkout, so runs started from worktrees count too.
A file whose process has ended is ignored, so a crashed run never blocks
training for good.

Python standard library only.
"""

import contextlib
import os
import pathlib
import subprocess
import time

TRAINER_PROGRAM_NAME = "pmm_train"


def timed_runs_folder() -> pathlib.Path:
    runtime_folder = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_folder is None:
        raise RuntimeError("XDG_RUNTIME_DIR is not set; timed runs cannot be registered")
    return pathlib.Path(runtime_folder) / "localmind" / "timed_runs"


@contextlib.contextmanager
def timed_run(card_free_wait_seconds: float, check_every_seconds: float):
    """Registers the caller as a timed run, then waits until no other trainer is on the card.

    Raises RuntimeError if another trainer still holds the card after the wait,
    because a timed result measured on a shared card would be unfair.
    """
    folder = timed_runs_folder()
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / str(os.getpid())
    marker.write_text("timed run\n")
    try:
        wait_until_no_trainer_on_card(card_free_wait_seconds, check_every_seconds)
        yield
    finally:
        marker.unlink(missing_ok=True)


def timed_run_active() -> bool:
    """True while a living process other than this one is registered as a timed run."""
    folder = timed_runs_folder()
    if not folder.exists():
        return False
    for marker in folder.iterdir():
        if not marker.name.isdigit():
            continue
        process_id = int(marker.name)
        if process_id == os.getpid():
            continue
        if pathlib.Path(f"/proc/{process_id}").exists():
            return True
    return False


def wait_until_no_trainer_on_card(wait_seconds: float, check_every_seconds: float) -> None:
    deadline = time.monotonic() + wait_seconds
    while trainers_on_card():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"another trainer still uses the graphics card after {wait_seconds:.0f} s; "
                               "the timed run was not started")
        time.sleep(check_every_seconds)


def trainers_on_card() -> list:
    """Process ids of trainer programs that hold graphics memory now."""
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    trainer_ids = []
    for line in result.stdout.splitlines():
        process_id = line.strip()
        if not process_id.isdigit():
            continue
        try:
            program_path = os.readlink(f"/proc/{process_id}/exe")
        except (FileNotFoundError, PermissionError):
            # Ended while being read, or another user's process: not one of our trainers.
            continue
        if os.path.basename(program_path) == TRAINER_PROGRAM_NAME:
            trainer_ids.append(int(process_id))
    return trainer_ids
