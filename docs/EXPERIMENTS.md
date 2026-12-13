# Experiments

Each experiment: question, setup, result, graph, conclusion.

None run yet. The first is the Phase 1 experiment (outline, PART 7). The SSD benchmark is a measurement, recorded in PERFORMANCE.md.

## 2026-12-12: 3-minute GPU trial (conversation data used for both stages)

Question: does the first PMM train on the RTX 2060, and how fast?
Setup: content/pmm.json settings, 1.58-bit dense weights, 650 steps.
Result: held-back bits/byte fell 5.33 -> 2.50; 18,000 bytes/s; 3.1 GB graphics memory.
Sample after 3 minutes: "How can help to a computer on the example may readed in society as a link-a coul".
Conclusion: it trains. Not yet compared with a normal network (the Phase 1 experiment).

## 2026-12-12 onward: run pmm1 (the real run)

Started 04:00. Files: data/runs/pmm1/log.csv (numbers), samples.txt (writing samples), events.txt,
supervisor.txt. English stage up to 72 training hours, then conversation.

## 2026-12-12: Phase 1 experiment, PMM vs a normal network at equal training time

Question: does the PMM learn as well as a normal network given the same graphics-card time? Does
the hand-set start help? How much faster is 16-bit training?
Setup: `python3 -I tools/compare_runs.py 30 normal pmm_random pmm_hand_set`, then
`compare_runs.py 10 pmm_32_bit`. Same data, same dense shape (8 layers, width 512). "normal" has no
page memory, no context memory, and full-precision weights. All 16-bit except pmm_32_bit.
CPU load from other programs varied (15 to 57) and affects bytes/s.

Held-back English, bits per byte (lower is better):

| Variant | 6.4 min | 12.8 min | 25.5 min | At step 10,000 | Bytes/s |
|---|---|---|---|---|---|
| normal | 1.970 | 1.841 | **1.738** | 1.792 | 39,043 |
| pmm_random | 2.001 | 1.889 | 1.799 | 1.804 | 28,387 |
| pmm_hand_set | 2.503 | 2.257 | 2.055 | 2.053 | 29,153 |
| pmm_32_bit (10 min run) | 2.044 at 8.3 min | | | | 16,258 |

Conclusions:
- Per byte of data the PMM learns as well as the normal network; per minute it is behind,
  because it is slower. Its point (memory that grows on the SSD without slowing each step) cannot
  show in 30 minutes. A fair test needs runs long enough for the normal network to run out of room.
- 16-bit is 1.75 times faster than 32-bit for the PMM, and learns at least as well per minute.
- The hand-set start (counted pages) is worse: the counted pages alone score 2.81 bits/byte, the
  model starts lower on training text (2.80 vs 3.40 at step 500) but generalises worse and learns
  more slowly afterwards. Likely causes, not yet tested: the large counted corrections dominate
  the output so the rest of the model gets weaker gradients early; and the Hadamard byte head
  fixes a pattern the model then has to undo. Switched off until tested.
- Decision: the main run pmm1 continues (no context memory, random start, now in 16-bit).

## 2026-12-12: Looped core (same weights run several times per byte)

Question: does running the middle blocks more than once per byte, with no extra weights, help?
Setup: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -I tools/compare_runs.py 30 pmm_loop`.
pmm_random plus blocks 2 to 4 looped, 1 to 3 passes per training step (drawn at random), 3 when
evaluated. Batches go through in 4 micro-batches (same gradients, tested) because the desktop,
Discord and the Claude app hold about 2 GB of the card's 6 GB; two earlier tries ran out of graphics memory.
Compared with the earlier pmm_random run (CPU load differed between the two).

| | 6 min | 12 min | 24 min | Bytes/s |
|---|---|---|---|---|
| pmm_random | 1.986 | 1.878 | 1.804 | 28,387 |
| pmm_loop (3 passes) | 2.147 | 2.050 | 1.893 | 16,417 |

Per training step the two are the same (about 1.88 at step 6,000). The trainer also scores the
looped model with 1 pass: 1.880 with 1 pass and 1.880 with 3, so after 30 minutes **the extra
passes add nothing** on next-byte prediction of English. The model learned to make the later
passes change almost nothing.

Conclusions:
- On held-back English the looped core only costs time. That is the expected weak spot: published
  looped models gain on multi-step reasoning tasks, not on predicting ordinary text, and this
  measure cannot show reasoning. A reasoning test (multi-step arithmetic, tracking variables) is
  needed before deciding; recurrent-depth models also feed the input into every pass, which this
  version does not.
- Chat cost is small if kept: when extra passes change little, the early exit stops after one.
- The main run stays without a loop.

## 2026-12-12: Looped core with the input fed into every pass, on reasoning puzzles

Changes after the first loop test: before each pass, the thought is mixed with the state that
entered the loop (`loop_input`, as in recurrent-depth models); and a reasoning test was built:
`tools/make_puzzles.py` writes chains of modulo-100 sums ("a=37;b=a+12;c=b-40;?c=") whose answers
must be computed while reading, up to 10 steps deep; `pmm_puzzles` scores exact answers on 3,000
held-back puzzles, for each pass count.

Run 1, the full PMM (`compare_runs.py 20 puzzle_plain puzzle_loop`): inconclusive. The looped
model only fitted the card (the desktop holds about 2 GB) in 8 micro-batches, so it reached 2,000
steps against 7,500. Plain 21.9% right; looped 14.1 / 13.7 / 13.4% with 1 / 2 / 3 passes.

Run 2, a small dense model (width 256, 6 layers, no page memory) that fits easily and learns
faster (`compare_runs.py 20 puzzle_small_plain puzzle_small_loop`), 20 minutes each:

| Model | Steps | Right overall | 1 step deep | 2 deep | 5 deep | 10 deep |
|---|---|---|---|---|---|---|
| plain | 17,500 | **39.3%** | 69% | 35% | 30% | 20% |
| looped, 1 pass | 10,500 | 21.1% | 26% | 18% | 20% | 27% |
| looped, 4 passes | 10,500 | 23.8% | 34% | 17% | 24% | 20% |

Conclusions:
- Feeding the input into every pass fixed the first problem: extra passes now improve the
  answers (21.1% with 1 pass to 23.8% with 4), where before they changed nothing.
- At equal training time the loop still loses clearly (23.8% vs 39.3%): each step costs more, so
  it gets 40% fewer steps, and it is further behind than that.
- Neither model computes long chains yet (about 20 to 30% from 3 steps deep onwards, partly
  guessing); 20 minutes is too short for that. Deciding needs equal-step runs and longer runs.
- Decision: the main run stays without a loop; the looped core stays available.
