# Training methods for the owner's hardware

Owner's requirement (2026-12-13): every model designed here must be trainable on the owner's PC
(RTX 2060 6 GB, 16 CPU threads, about 1.6 TB free SSD), by inventing training methods that fit
the hardware, not by shrinking the project.

## The rule every method works against

Training cost is about 6 x (weights used per word) x (words trained on) calculations. The RTX 2060
does about 6e12 a second in practice. So a method can only win in three ways:
1. use fewer weights per word, while the model's total size stays large;
2. need fewer words of text to learn the same amount;
3. do each calculation faster on this card.
Memory (128 GB of training state for 8B weights) is solved by keeping training state on the SSD;
calculations are the real limit and every method below targets them.

## Target (owner, 2026-12-13)

Two separate designs that work together:

| Part | Weights | Used per word | Where it lives |
|---|---|---|---|
| Core | 8B (about 2 GB at 1.58 bits) to start; not a limit | a fragment, chosen per word | RAM; may be kept on the SSD and streamed if needed |
| Experts | growing toward 1T (about 200 GB at 1.58 bits) | a few, chosen by the core's router | SSD, streamed |
| Page memory (count pages, library, project context) | any size | a few pages | SSD, trained as it reads |

The core operates the experts: its router picks a few per word and their outputs feed back into it.
Pages are trained as the model reads (owner): every page a word looks up is updated from that
word's error, by sparse gradient updates and by local count updates, so only the few pages used
change. This is cheap per word, like the experts, and the pages keep learning while in use.

What this means for training cost:
- Experts are cheap to grow: each word trains only the few experts it used, so adding experts up
  to 1T adds SSD space, not work per word.
- The core is fragmented too (owner): it stays separate from the experts, but each word uses only
  a fragment of it, and 8B is a starting size, not a limit. Easy bytes can use a small fragment
  and hard ones more (how fragments are chosen is part of the contest). Training cost per byte
  follows the fragment used, not the core's total size.
- Rough arithmetic, not a promise: with about 1B of the core used per byte, the RTX 2060 trains
  about 1,000 bytes a second, so 1 billion bytes in about 12 days before any other method's
  savings.

## Weight format (owner, 2026-12-13)

A preference for speed and efficiency, not a hard rule (owner): where a part learns or reasons
clearly better at higher precision (for example 4-bit or 8-bit), the numbers decide, and the
trade-off (score against size and speed) is reported. The default is that every active weight
is 1-bit (-1/+1) or 1.58-bit (-1/0/+1): core fragments, experts and their
hot-swapped adjustments, the router and the embeddings. Hot-swapped experts are applied as a
separate ternary path whose output is added to the core's, so both stay ternary. The only numbers
kept at higher precision are the scale factors (one or a few per layer, as in BitNet) and the
normalisation gains, a tiny share of the model. During training today's method keeps a
higher-precision copy of each weight; method 8 (counter-trained weights) aims to remove it.
1-bit and 1.58-bit are both tested: 1-bit halves storage, 1.58-bit keeps zero ("ignore this input").

## Rules from the design review (2026-12-13)

**Who chooses which weights (fix 7).** Three timescales, each with one owner:
1. Per task (seconds to hours): the task selector picks the hot-swapped expert set and the core's
   budget (how many fragments it may use). It runs when a task starts and whenever the core's
   running confidence on the task drops below a threshold. Swaps happen only between sentences.
2. Per sentence or step: nothing new is loaded from the SSD except by the task selector.
3. Per byte: the fragment selector inside the core picks fragments, only among the fragments and
   experts already loaded for the task, within the task's budget. It never reads the SSD.
So SSD reads happen per task or sentence, never per byte, and the two selectors cannot conflict:
the task selector sets the menu and the limit, the byte selector chooses from it.

**SSD writes (fix 5).** Training on the SSD has a daily write budget in the settings (default: a
share of the drive's rated lifetime writes spread over 5 years); the trainer counts bytes written
and pauses SSD-backed training when the day's budget is spent. Counters and expert updates are
batched in RAM and written in large sequential blocks. Real (uncached) SSD read speed is measured
with tools/ssd_bench.cpp (direct reads past the file cache) and every SSD-backed design is also
benched with direct reads, so cached results are never reported as SSD speed.

**Sizes (fix 6).** A method that wins on the small test model is confirmed at two larger sizes
(for example about 4x and 16x the weights) before it is stacked into the design; results that
reverse with size are reported, not stacked.

**Growing with the data (fix 1).** Experts are added as training text grows, not up front: a new
batch of experts is created only when existing experts are saturated (their score stops improving
on their own share of text), and each expert's share of text and improvement is logged, so idle,
untrained experts are visible and are not counted as model size.

## Methods to build and test

0. **Fragmented core (new combination).** The core is split into blocks; a cheap selector picks
   which blocks each byte uses (fewer for easy bytes, more for hard ones). Ideas to test: routed
   blocks inside each layer, skipping whole layers for confident bytes, and growing new blocks
   when the core is overloaded.
   Owner's aim: the amount used scales with the task, from a few million weights for a simple
   reply to billions for a large coding project, chosen automatically. To make that work, the
   core is trained so that small fragments work on their own (nested: the first fragment is a
   complete small model, each further fragment refines it), and a budget per word and per task
   decides how far to expand. Measured: score and weights used per byte on easy and hard text.

1. **Pages handle the easy bytes (new).** Round 1 showed count pages (chunk_graph) learn fast
   and cheaply and are confident on many bytes. The core is trained only where the pages are
   unsure, and learns to correct the pages rather than relearn what they know. If the pages are
   confident on most bytes, the core does a fraction of the work per word of text.
   Measure: share of bytes skipped, and score per GPU-hour against training on every byte.
2. **Experts streamed from the SSD (new for this hardware).** Words are grouped by which experts
   the router picks; each expert's weights and optimizer state are read from the SSD once per
   group, trained on the whole group on the graphics card, and written back. SSD writes are
   batched and counted against a daily limit.
   Measure: SSD reads and writes per word, graphics card busy time, score per GPU-hour.
3. **Grow while training.** Start small (few layers, few experts) and grow in steps that keep
   what was learned (new layers start as pass-throughs, new experts as copies that then split),
   so early training is cheap.
   Measure: score per GPU-hour against training at full size from the start.
4. **Teacher probabilities.** The uncensored teachers' next-piece probabilities carry far more
   signal per word than the plain next byte (part 1 of this is built:
   tools/teacher_probabilities.py). Fewer words for the same learning.
   Measure: words needed to reach a score, with and without.
5. **Train on what it gets wrong.** Each block of text is scored before training; blocks the
   model already predicts well are skipped or shown rarely, hard blocks more often.
   Measure: score per GPU-hour against plain shuffled text.
6. **Fast ternary arithmetic.** The core's weights are ternary; the RTX 2060 has integer
   tensor cores. Forward and backward in 8-bit integers where it does not hurt learning.
   Measure: calculations per second and score per GPU-hour against 16-bit.
   Own graphics-card code (CUDA toolkit 12.6, owner asked 2026-12-13) for this, tested one at a
   time against LibTorch's ordinary kernels: weights packed 2 bits each (8 times less memory
   traffic than 16-bit); ternary products as bit masks with population counts (dozens of weights
   per instruction); the 2060's 8-bit and 4-bit integer tensor cores; fused steps (one pass over
   memory instead of several); skipping zero weights; routing, expert gathering and counter
   updates done on the card. Further ideas (2026-12-13), each benchmarked before use:
   lookup-table products (groups of 4 ternary weights index a table of precomputed partial sums);
   counters updated inside the backward pass so gradients are never stored (new); per-byte early
   exit decided on the card without a round trip (new combination); weights kept resident on chip
   while many bytes stream through; weights generated from seeds on the card instead of stored
   (new, speculative; owner asked 2026-12-13 to try it on parts too if the whole model fails:
   first the hot-swapped expert adjustments as seed-generated bases times learned coefficients,
   then wide feed-forward layers as seeded random weights with a learned keep/flip mask, never the
   embeddings, router or attention outputs); bytes sorted by expert so each expert runs as one dense batch; experts on
   the CPU and the core on the card working at the same time, with expert reads overlapped.
   These make the model cheaper to run and train, so the same card fits
   a bigger model or more training; they do not by themselves make it smarter.

   Several cards (owner, 2026-12-13), for rented cloud training only; the finished model still runs
   within the home budget. Core: data-parallel, each card trains on different text and the
   changes are averaged after each step (LibTorch's ProcessGroupNCCL, present in .tools/libtorch:
   libnccl.so.2 and torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp). Experts: each card trains
   its own experts with almost no coordination, which suits cards without fast links between them
   (rented RTX 4090/5090). Tested first on one card against today's trainer for identical results.
   Rented-machine script (owner, 2026-12-13): one script sets up a rented machine (toolchain,
   data, build, tests), runs the CPU contest entries in parallel on its cores beside the card
   training, copies results and checkpoints home, and shuts the machine down when done so no
   idle hours are billed. Spending log: data/cloud/spending.csv (date, provider, machine, hours,
   cost, running total for the month against the owner's monthly budget). Every rental still gets
   one short confirmation of machine, hours and total; a whole week's planned rentals can be
   confirmed together. Above the monthly budget: stop and ask.

7. **Idle-time training.** Training runs only when the PC is idle (already the owner's goal),
   with checkpoints, so months of idle time add up without the owner noticing.

Labels from here on: known / new combination / new (no precedent known). Methods 1-3 above are
new combinations; 4-7 are known. Every round includes at least two "new" entries, even ones
likely to fail, tested cheaply on small models first.

8. **Counter-trained ternary weights (new).** Each weight is -1, 0 or +1 with a 1-byte counter of
   whether flipping it would have reduced the error on recent batches; past a threshold it
   flips. No floating-point copy and no optimizer state: about 1 byte of training state per
   weight instead of about 16, integer arithmetic only.
   Full design, "ternary-native training" (owner asked for training in 1.58 bits, 2026-12-13):
   - weights stored packed at 1.58 bits; per weight only a small integer counter (8 bits, then
     tested at 4 and 2 bits), no floating-point copy and no optimizer state;
   - **flip budget (new):** in place of a learning rate, a share of weights allowed to flip per
     step (for example 1 in 10,000), given to the weights whose counters show the strongest and
     most consistent evidence; the budget shrinks over training like a learning-rate schedule;
   - **stochastic flips (new combination):** a weight flips with a probability proportional to its
     evidence, so tiny pressures still move weights on average, as a precise copy would;
   - **evidence from gradient signs:** counters add only the sign of each gradient, scaled per
     layer, so gradients can be 8-bit and the counters never overflow;
   - activations and gradients in 8-bit integers on the RTX 2060's integer tensor cores; ternary
     products need only additions and subtractions, so custom kernels can skip multiplications;
   - expert counters live on the SSD with the experts and load only when the expert is used.
   Memory per weight in training: about 1.2 bytes (0.2 packed weight, 1 counter) instead of about
   16, about 13 times less; with 2-bit counters about 0.45 bytes. Speed gain from integer
   arithmetic: to be measured, not assumed.

9. **The model writes its own lessons (new).** The pages find where the core keeps failing; the
   core writes short training texts aimed at those gaps; the pages check them; the core trains
   on the ones that pass.
10. **Write by day, distil at night (new).** New knowledge goes only into SSD pages while in use;
    a short nightly session trains the core on the most-used pages, which are then freed.

11. **Experts hot-swapped into the core's weights (new combination; owner, 2026-12-13).** Each
    expert is a change to the core's own weights (a small low-rank change per layer, kept on the
    SSD). For a task or a stretch of text, the chosen experts are added into the core's layers,
    so they act as part of the core rather than as a side network; when the task changes they
    are swapped out. Applied as core output plus the expert's low-rank change (identical to
    merging, without rewriting the core). Swapping per task or per sentence is cheap; per byte
    is not. The core is trained from the start with these slots, so experts and core fit
    together. Risks to measure: experts interfering when several are added at once, and swap
    cost. Measured: score with and without, swap time, SSD reads per swap.

## How methods are judged

A training contest, like the design contest: each method against the current PMM training on
the same text and the same held-back test, scored by held-back bits/byte per GPU-hour, with a
learning curve run until a doubling of GPU time gains less than 0.01 bits/byte. Methods are
first tested on a small model (about 100-300M weights) for hours, and the ones that win are
stacked and then used on the full 8B design.

## Honest limits

- A dense 8B (all weights used for every word) cannot be trained on an RTX 2060 in reasonable
  time by any method known; this design avoids needing one.
- Methods 1, 2 and 3 are new combinations; how much each saves is unknown until measured.
- A core used whole for every byte would cost about 5e10 calculations per byte at 8B (about 125
  bytes a second on the RTX 2060); the fragmented core and the methods above must cut this, and
  how far they do is the contest's question.
