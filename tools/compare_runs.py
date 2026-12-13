#!/usr/bin/env python3
"""Phase 1 experiment: trains several model variants for the same training
time on the graphics card, then compares their held-back scores.

Each variant starts from content/pmm.json and changes a few settings. Runs go
one after another (the card fits one at a time) into data/experiments/<name>.
Scores are compared at the same number of training hours, read from each
run's log.csv; time spent counting for the hand-set start is not training
time and is reported separately in that run's events.txt.

Usage: python3 tools/compare_runs.py <training minutes per variant> [variant ...]
Variants: normal, pmm_random, pmm_hand_set, pmm_loop, puzzle_plain, puzzle_loop,
          puzzle_small_plain, puzzle_small_loop, pmm_32_bit, small_pmm
Each variant is a timed run (tools/card_sharing.py): background training pauses
while it runs, and it waits for the card to be free before starting.
Python standard library only.
"""

import csv
import json
import pathlib
import signal
import subprocess
import sys
import time

import card_sharing
import train_supervisor

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "pmm.json"
TRAINER_PATH = PROJECT_ROOT / "build" / "release" / "pmm_train"
PUZZLE_SCORER_PATH = PROJECT_ROOT / "build" / "release" / "pmm_puzzles"
DATA_ROOT = PROJECT_ROOT / "data"
# Variants train on data/prepared unless they name another folder in data/.
DEFAULT_DATA = "prepared"
EXPERIMENT_FOLDER = PROJECT_ROOT / "data" / "experiments"
# Evaluations every 500 steps give a curve fine enough to compare runs of
# half an hour; the main run evaluates less often to save time.
EVALUATE_EVERY_STEPS = 500
# Extra wall-clock time for the hand-set start's counting pass before training.
COUNTING_ALLOWANCE_SECONDS = 15 * 60
STOP_WAIT_SECONDS = 300

SMALL_PUZZLE_MODEL = {
    "context_bytes": 256, "model_width": 256, "layer_count": 6, "attention_heads": 4,
    "memory_layers": "none", "context_memory_rows": 0, "workbench_width": 768,
}
SMALL_PUZZLE_TRAINING = {"hand_set_start": 0, "batch_size": 32, "micro_batches": 1}

VARIANTS = {
    # A normal network: the same size and training, but no page memory,
    # no context memory and ordinary 32-bit weights (trained in 16-bit).
    "normal": {
        "model": {"memory_layers": "none", "context_memory_rows": 0, "ternary_weights": 0},
        "training": {"hand_set_start": 0},
    },
    "pmm_random": {"model": {}, "training": {"hand_set_start": 0}},
    "pmm_hand_set": {"model": {}, "training": {"hand_set_start": 1}},
    # pmm_random with a looped core: blocks 2 to 4 (workbench, memory,
    # workbench) run 1 to 3 times per step, 3 times when evaluated. Batches
    # go through in four pieces so the extra passes fit in graphics memory.
    "pmm_loop": {
        "model": {"loop_first_block": 2, "loop_last_block": 4, "loop_passes": 3},
        "training": {"hand_set_start": 0, "micro_batches": 4},
    },
    # Reasoning puzzles (tools/make_puzzles.py) without and with the looped
    # core; score them with build/release/pmm_puzzles.
    "puzzle_plain": {"model": {}, "training": {"hand_set_start": 0}, "data": "puzzles"},
    # Eight micro-batches: the desktop holds about 2 GB of the 6 GB card.
    "puzzle_loop": {
        "model": {"loop_first_block": 2, "loop_last_block": 4, "loop_passes": 3},
        "training": {"hand_set_start": 0, "micro_batches": 8},
        "data": "puzzles",
    },
    # A small dense model on the puzzles: it fits the card beside the desktop
    # and trains far enough in minutes to show whether loops help reasoning.
    # The looped one has the same weights, with blocks 2 and 3 run 1 to 4 times.
    "puzzle_small_plain": {"model": SMALL_PUZZLE_MODEL, "training": SMALL_PUZZLE_TRAINING, "data": "puzzles"},
    "puzzle_small_loop": {
        "model": {**SMALL_PUZZLE_MODEL, "loop_first_block": 2, "loop_last_block": 3, "loop_passes": 4},
        "training": SMALL_PUZZLE_TRAINING,
        "data": "puzzles",
    },
    # The same as pmm_random in 32-bit, to measure what 16-bit training gains.
    "pmm_32_bit": {"model": {}, "training": {"hand_set_start": 0, "half_precision": 0}},
}

# Training-methods contest baseline (docs/TRAINING_CONTEST.md): a small PMM
# that trains far enough in an hour to compare training methods fairly.
SMALL_PMM_MODEL = {
    "context_bytes": 512, "model_width": 256, "layer_count": 6, "attention_heads": 4,
    "memory_layers": "1,3,5", "memory_keys_per_half": 128, "workbench_width": 768,
    "context_memory_rows": 0,
}
# Checkpoints every 5 minutes so the blow-up guard can roll back in an hour-long
# run (with the default hourly checkpoint it has nothing to return to and stops).
SMALL_PMM_TRAINING = {"hand_set_start": 0, "batch_size": 16, "micro_batches": 1, "checkpoint_every_minutes": 5}
VARIANTS["small_pmm"] = {"model": SMALL_PMM_MODEL, "training": SMALL_PMM_TRAINING}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    training_minutes = float(sys.argv[1])
    names = sys.argv[2:] or ["normal", "pmm_random", "pmm_hand_set"]
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        print(f"Unknown variants: {unknown}. Known: {list(VARIANTS)}")
        return 1

    base_settings = json.loads(SETTINGS_PATH.read_text())
    for name in names:
        data_folder = DATA_ROOT / VARIANTS[name].get("data", DEFAULT_DATA)
        run_variant(name, variant_settings(base_settings, VARIANTS[name]), data_folder, training_minutes)
    print_comparison(names)
    for name in names:
        if VARIANTS[name].get("data") == "puzzles":
            score_puzzles(name)
    return 0


def score_puzzles(name: str) -> None:
    """Exact-answer accuracy on held-back puzzles, on the CPU (the card may be training)."""
    run_folder = EXPERIMENT_FOLDER / name
    settings = json.loads((run_folder / "settings.json").read_text())
    command = [str(PUZZLE_SCORER_PATH)]
    for key, value in settings["model"].items():
        command += [f"--{key}", str(value)]
    command += ["--run_folder", str(run_folder), "--device", "cpu",
                "--puzzles", str(DATA_ROOT / "puzzles" / "accuracy_test.tsv")]
    print(f"\nPuzzle accuracy, {name}:", flush=True)
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def variant_settings(base: dict, changes: dict) -> dict:
    settings = json.loads(json.dumps(base))
    for section in ("model", "training"):
        settings[section].update(changes[section])
    settings["training"]["evaluate_every_steps"] = EVALUATE_EVERY_STEPS
    return settings


def run_variant(name: str, settings: dict, data_folder: pathlib.Path, training_minutes: float) -> None:
    run_folder = EXPERIMENT_FOLDER / name
    if run_folder.exists():
        raise SystemExit(f"{run_folder} already exists; move or delete it first so results are never mixed")
    run_folder.mkdir(parents=True)
    (run_folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    command = [str(TRAINER_PATH)]
    for section in ("model", "training"):
        for key, value in settings[section].items():
            command += [f"--{key}", str(value)]
    command += ["--data_folder", str(data_folder), "--run_folder", str(run_folder), "--device", "cuda"]

    wall_seconds = training_minutes * 60
    if settings["training"]["hand_set_start"]:
        wall_seconds += COUNTING_ALLOWANCE_SECONDS
    print(f"{name}: training for {training_minutes:g} minutes", flush=True)
    supervisor_settings = settings["supervisor"]
    with card_sharing.timed_run(supervisor_settings["timed_run_card_wait_seconds"],
                                supervisor_settings["check_every_seconds"]), \
            open(run_folder / "trainer_output.log", "w") as output:
        trainer = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                                   env=graphics_memory_limit_environment(settings))
        stop_at = time.monotonic() + wall_seconds
        while trainer.poll() is None and time.monotonic() < stop_at:
            if training_hours_reached(run_folder) >= training_minutes / 60:
                break
            time.sleep(10)
        if trainer.poll() is None:
            trainer.send_signal(signal.SIGTERM)
            trainer.wait(timeout=STOP_WAIT_SECONDS)
    if trainer.returncode != 0:
        raise SystemExit(f"{name} failed with code {trainer.returncode}; see {run_folder / 'trainer_output.log'}")


def graphics_memory_limit_environment(settings: dict) -> dict:
    """Experiments stay within the owner's graphics memory budget too (see tools/train_supervisor.py)."""
    supervisor_settings = settings["supervisor"]
    return train_supervisor.graphics_memory_limit_environment(
        supervisor_settings["graphics_memory_limit_mib"] - supervisor_settings["cuda_context_mib"])


def training_hours_reached(run_folder: pathlib.Path) -> float:
    rows = read_log(run_folder)
    if not rows:
        return 0.0
    return float(rows[-1]["training_hours"])


def read_log(run_folder: pathlib.Path) -> list:
    path = run_folder / "log.csv"
    if not path.exists():
        return []
    with open(path) as file:
        return list(csv.DictReader(file))


def score_at(rows: list, hours: float, column: str) -> float:
    """The score at a given number of training hours, read between evaluations."""
    previous = None
    for row in rows:
        row_hours = float(row["training_hours"])
        if row_hours >= hours:
            if previous is None:
                return float(row[column])
            span = row_hours - float(previous["training_hours"])
            share = (hours - float(previous["training_hours"])) / span
            return float(previous[column]) + share * (float(row[column]) - float(previous[column]))
        previous = row
    return float(rows[-1][column])


def print_comparison(names: list) -> None:
    logs = {name: read_log(EXPERIMENT_FOLDER / name) for name in names}
    missing = [name for name, rows in logs.items() if not rows]
    if missing:
        print(f"No evaluations yet for: {missing}")
        return
    common_hours = min(float(rows[-1]["training_hours"]) for rows in logs.values())
    checkpoints = [common_hours * share for share in (0.25, 0.5, 1.0)]
    print(f"\nHeld-back English, bits per byte (lower is better), at equal training time:")
    header = "variant".ljust(14) + "".join(f"{hours * 60:>9.1f} min" for hours in checkpoints) + "   bytes/s"
    print(header)
    for name, rows in logs.items():
        scores = "".join(f"{score_at(rows, hours, 'english_validation_bits_per_byte'):>13.3f}" for hours in checkpoints)
        speed = sum(float(row["bytes_per_second"]) for row in rows[1:]) / max(1, len(rows) - 1)
        print(name.ljust(14) + scores + f"{speed:>10.0f}")


if __name__ == "__main__":
    sys.exit(main())
