# The training-methods contest

Goal and methods: docs/TRAINING_METHODS.md. The owner approved using the graphics card for it
(2026-12-13).

## Rules

- Baseline: the `small_pmm` variant in tools/compare_runs.py (context 512, width 256, 6 layers,
  page memory in layers 1, 3 and 5, ternary weights, 16-bit training), trained for 60 minutes of
  training time on data/prepared.
- A method is a new variant of the same small model, changed only by the method, trained for the
  same 60 minutes on the same data, scored on the same held-back English (bits/byte, lower is
  better) at equal training time. Also reported: bytes trained per second and peak graphics memory.
- Screening (owner asked to speed up, 2026-12-13): each method first gets a 20-minute run,
  compared with the baseline at 20 minutes; only methods that beat or nearly match it get the
  full 60-minute run.
- One run on the graphics card at a time: every run is wrapped in
  `flock /mnt/data/AISim/data/contest/gpu.lock ...`.
- Winners get a learning curve run until a doubling of training time gains less than 0.01
  bits/byte, then are stacked and moved to the full design.
- Each method is labelled known / new combination / new.

## Baseline result (2026-12-13)

`small_pmm`, 60 minutes on the RTX 2060, 5-minute checkpoints, no blow-up stop:

| Training time | 13.4 min | 26.9 min | 53.8 min |
|---|---|---|---|
| Held-back English, bits per byte | 1.886 | 1.828 | 1.765 |

Speed 85,353 bytes/s. Methods are compared with these numbers at equal training time.
