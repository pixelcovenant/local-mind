# Local Mind

A language model designed to run and keep learning on an ordinary home PC: an RTX 2060 with a
budget of 3 GB of graphics memory and 8 GB of RAM for the model.

## The idea

Most of the model's knowledge lives outside the graphics card: in memory pages on the SSD and in
sparse experts, so a small dense core can draw on more knowledge than fits on the card. Whether
that works is being tested, not assumed.

## How designs are chosen

A contest. Every design is scored on the same held-back text (bits per byte) and a reasoning
bench, under the same memory limits, and only measured winners are kept. Failed designs are
recorded too. See [docs/CONTEST.md](docs/CONTEST.md) and
[docs/TRAINING_CONTEST.md](docs/TRAINING_CONTEST.md).

## Status (December 2026)

- Byte-level trainer (C++, LibTorch) with a supervisor that shares the graphics card with games
  and other programs.
- Baseline: 1.765 bits per byte on held-back English after 54 minutes of training on the RTX 2060.
- CPU contest of memory designs, and a reasoning bench.
- No claims of capability beyond the measurements in docs/.

## Layout

`mind/` the model and trainer. `contest/` contest bench and designs. `tools/` data, training,
benchmark and build scripts. `tests/` tests. `content/` settings. `docs/` results and methods.
Model files and datasets are not in this repository.
