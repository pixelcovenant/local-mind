# The design contest

The owner asked (2026-12-13) for competing designs, built and compared, to find the best one for
the two goals in `docs/PAGE_WALKER.md`: different from current AI, and the ability of a far larger
model on a consumer PC without taking it over.

## Rules for every design

- One `.cpp` file in `contest/designs/` (helpers may go in `contest/designs/<design>/*.h`),
  registered with `LM_REGISTER_DESIGN` (see `contest/predictor.h`).
- **One thread, the CPU only.** No graphics card.
- **No backpropagation through a network** and no separate training phase: the design learns
  while it reads, byte by byte, from local updates only. A small single-layer mixer trained by
  its own error is allowed (that is a local rule, not backpropagation through layers).
- **RAM limit 2 GB** for the whole process, pages cached in RAM included. Pages may also be kept
  on the SSD in `settings.work_folder`.
- `predict()` returns strictly positive probabilities that add up to 1.
- With learning off, the design must not change what it has learned.
- No new libraries: C++20 and the standard library only. Warnings are errors.
- Code follows the owner's standards in `CLAUDE.md` (readable, named constants, no stubs).

## Home check (owner, 2026-12-13)

Rented machines only speed up training and screening. Every finalist, and every model trained on
a rented machine, is benchmarked on the owner's PC (RTX 2060 6 GB, 31 GB RAM, 16 threads) before
it counts, within the budget (8 GB RAM, 3 GB graphics memory, lowest priority):
- running: reply speed and memory in chat, on the card and in game mode on the CPU alone;
- training: it keeps learning at home (pages trained as it reads, experts, core updates) at a
  measured speed, inside the same budget.
A design that only fits or only trains on rented hardware fails the goal, whatever its score.

## Deadline plan (owner, 2026-12-13)

The model is complete by 31 January 2027 at the latest:
- about 5 January: design frozen with the entries that have won by then (training-speed entries
  are tested first so they are in);
- remaining entries keep running and are added later as upgrades (the design is modular), so no
  idea is dropped;
- about 6-31 January: training on rented cards, the 2060
  and Kaggle's free cards;
- 31 January: home check on the owner's PC, then handed over. It keeps learning at home.
- Success test (owner): level 2 of the capability ladder below by 31 January; anything less
  counts as a failure, reported plainly with what was learned.

## Speed-ups for the January model (owner approved all six, 2026-12-13)

Estimated together to lift level-2 odds from about 35-45% to about 50-60% (estimates, not measured).
1. Start training now, not on 5 January. Teacher predictions do not depend on the final design, so
   the cloud teachers start saving them as soon as the rental script works; the 2060 pre-trains a
   core in the planned style with the best settings so far, whenever the contest runs leave it free
   (one training job on the card at a time). Most of what it learns carries over if the design changes.
2. Aim training at what level 2 tests: the January mix leans to maths, code, logic and recall,
   and the big teachers spend their time there.
3. Size the core for level 2: about 0.5-1B active parameters, where pages and experts give the
   biggest edge over same-size models; recall over whole projects is our planned strength.
4. Tools allowed in the level-2 test (S9, thinking in tiny programs: run code to check maths and
   code), and the comparison models get exactly the same tools, so the test stays fair.
5. Cheaper compute: interruptible Vast rentals (checkpoint often) and Kaggle's free cards once the
   owner saves the token.
6. Fallback: if the shared interface layer fails, experts attach to our core only and core dropout
   covers the rest. Protects the date, not the odds.

## After January: toward a strong model in 3-12 months (owner approved, 2026-12-13)

Estimated to lift the 3-12 month odds from about 35-45% to 45-55% (55-65% with item 1 or extra
hardware); estimates, not measured.
1. Free research compute: apply to research compute and credit programs. Claude drafts, the owner
   reviews and sends every application (docs/COMPUTE_APPLICATIONS.md).
2. Teacher predictions are a growing library: every rented hour adds to it, every later run reuses
   it, and newer uncensored open teachers are added as they are released (owner approves each).
3. Learning from use: chats, verified inventions and corrected mistakes become training text; the
   owner approves what is kept.
4. Experts grow on the SSD every month as existing ones become well trained.
5. A monthly frozen test on the capability ladder; parts that do not help are switched off.
6. The model improves its own training once capable (S10, S24).
7. Hardware (owner's call): a used 24 GB card would make home training a second engine.
8. Local coding models on rented machines write routine code; Claude reviews it, saving Claude usage.

## Capability ladder: what results each claim needs (2026-12-13)

No claim of AGI or ASI without these, scored on test sets frozen and sealed before the model
sees them, checked for contamination, and graded by code or independent graders:
1. Useful model: clearly above chance on every part of the reasoning bench; chats coherently.
2. Matches its size (changed by the owner, 2026-12-13): at or above the AVERAGE score of a fixed
   list of open models with about the same active parameters, on maths, code, logic and recall.
   The list (several makers and release years, licences allowing evaluation) is chosen and frozen
   before our model is scored, so it cannot be picked to suit the result.
   Owner, 2026-12-13: with the two-core design, the level-2 test runs with the open core switched
   off, so only our own parts are scored (our core, our experts and our pages), against open models
   with the same active size as those parts.
3. Human level (the bar for "AGI"): at or above skilled-human level across all of: competition
   maths, real software tasks in unseen repositories, graduate-level science questions,
   novel abstraction puzzles, long projects spanning days without losing track, and learning a
   new skill from a few examples.
4. Beyond every human expert (the bar for "ASI"): above the best human experts in every one of
   those areas, not just some, and producing new results (proofs, programs, findings) that
   outside experts verify as correct and previously unknown.

## Invention bench (planned, 2026-12-13)

Purpose (owner): invention in technology and science to advance society and improve lives, not
art or open-ended taste. So checking is mostly possible: code and benchmarks for software and
algorithms, proof checkers for maths, simulators for physics, chemistry, materials, circuits and
engineering, and a search of published work for novelty. Ideas that need a real experiment are
ranked by predicted value and confidence and handed to people to test. Each new checker or
simulator is a new dependency and is asked for first.

Fresh problems with checkable answers that cannot be in any training text, generated after the
model is frozen: faster algorithms for small tasks (sorting networks, bit tricks, checked by
running them), new identities checked numerically, puzzles generated by code. Scores: share of
ideas verified correct, share not found in the training text or pages, and measured usefulness
(speed gained, steps saved). Verified ideas become training text and pages, so invention feeds
learning.

## How designs are scored

`build/contest/contest_bench <design> --train-seconds S --validation-bytes N --results F`

1. **Learning:** the design reads the PG-19 English training text from the start, learning as it
   goes, for S seconds of CPU time.
2. **Held-back score:** learning off, it is scored on the first N bytes of the PG-19 validation
   books, in bits per byte (lower is better). This is the same held-back text the current model
   (PMM) is scored on; PMM reached 1.56 after about 13 hours on the graphics card.
3. Also reported: speed on held-back text, peak RAM, and the size of what it learned.

Main comparison: 1 hour of CPU time each (one core), 2 MB held back. Then the size test for the
best designs: longer runs and larger page memory, to see whether size turns into ability.

| Reference | Held-back bits/byte |
|---|---|
| counting_baseline (counts after the last two bytes; 20 s) | 2.885 |
| PMM, current model (graphics card, about 13 h) | 1.56 |

## Round 1 results (2026-12-13)

One CPU core each, lowest priority, two runs at a time; 2 MB held back (the first 2 MB of the
PG-19 validation books, harder than the first 1 MB used in the agents' 5-minute runs).

| Design | 1 CPU-hour: held-back | Text read | While learning | Peak RAM |
|---|---|---|---|---|
| chunk_graph | **1.757** | 1,205 MB | 1.657 | 1,872 MB |
| page_walker | 1.776 | 837 MB | 1.617 | 1,649 MB |
| sparse_memory | 1.829 | 176 MB | 1.647 | 1,550 MB |
| context_mixing | 1.888 | 459 MB | 1.626 | 1,615 MB |

chunk_graph on the same 2 MB after 5 minutes: 1.829. So an hour gained 0.07, then the 2 GB of
tables are full and older contexts are pushed out.

What round 1 showed:
- All four learn only contexts they have literally seen; none generalises to similar text.
- The new parts (page_walker's inner steps, sparse_memory's shared codes, chunk_graph's chunks)
  were worth 0 to 0.04 bits/byte.
- They are capacity-bound inside 2 GB of RAM: pages on the SSD are the obvious next step.
- Only chunk_graph was rescored at 5 minutes on the same 2 MB; the others' 5-minute numbers used
  1 MB and are not comparable with this table.

## Plan from round 3 on (owner, 2026-12-13)

Goal (owner, 2026-12-13): the intelligence and ability of an ASI, optimized to run on consumer
hardware without taking over the PC; running purely from the SSD is no longer required (every
claim measured). Neural training of a small core is allowed again; round 1-2 showed that local rules
alone add at most 0.03 bits/byte of generalisation.

Design under test, "small mind, huge library":
- small core in RAM (about 100M-2B weights, 1.58-bit), trainable on the owner's RTX 2060;
- knowledge library on the SSD: "fingerprint -> what came next" entries plus exact-context pages,
  written as it reads (learning = writing pages, no retraining);
- project memory on the SSD: past context in blocks on the SSD, a small summary per block in RAM,
  the top 16-32 blocks read per step plus a recent window in RAM; RAM stays flat as context grows.

Reasoning ideas every round tests (one at a time, against a plain core of equal hardware):
1. looping core: the same weights run several times on hard steps (more thinking from time, not RAM);
2. skills on the SSD: pages hold procedures, loaded when needed;
3. search with checking: several solution paths, each checked (run the code, redo the sum);
4. learning during the problem: pages written about the current problem while solving it;
5. reasoning as programs: write and run small programs instead of long reasoning in its head;
6. notes it keeps for itself on long projects.
7. experts on the SSD: many small expert networks stored on the SSD; a router in RAM picks a few per
   word, they are read into a small buffer, used and dropped; often-used experts stay in a RAM
   cache. Measured: score against a plain core, SSD reads per word, words per second.

Reasoning levers that cost no extra RAM or graphics card when running (tested the same way):
- training: reasoning-heavy data (worked solutions, code with tests); learning from checked
  answers (reward only correct maths/code); learning teachers' worked steps; self-improvement
  loop (solve with search and checking, then train on the successes);
- when running: thinking in steps; majority vote over several tries; a small checker model that
  scores each step; splitting problems into parts with notes;
- tools: calculator and code runner; maths and logic solvers (each a new dependency: ask the owner);
- memory: linked fact pages on the SSD for multi-step questions.

Benches:
- text: bits/byte on held-back text (this bench);
- reasoning (built, see Reasoning bench below): frozen maths word problems (GSM8K, MIT), small coding tasks graded by
  running tests, multi-step logic puzzles generated by code;
- long projects: facts and dependencies planted deep in a large project, then used correctly;
- light: RAM, CPU, SSD reads and writes per word, logged on every run.

Each round: test fairly (same text, same time, learning curves), keep the best, write down why
the rest lost, design the next round against those weaknesses, report to the owner.

## Contestants added by the owner (2026-12-13)

- **PMM, the model built before the contest**, scored on the same 2 MB held-back test from its
  latest checkpoint (step 289,009), so the yardstick is measured the same way as everyone else.
  Needs a small scoring tool (LibTorch), built after the current LibTorch work so builds never
  overlap.
- **combined**: every design in one model, members created through the design registry, their
  predictions mixed by a learned single-layer mixer, inside the same 2 GB limit (split between
  members; members that do not earn their RAM are dropped). Later rounds add PMM and each new
  design to it.

## Bundles (owner, 2026-12-13): how entries are run from now on

Ideas that stack (change different parts) are built together with on/off switches and run as one
bundle against the baseline. Order: data choice and teacher first (most value for January).

| Bundle | Members |
|---|---|
| Data choice | S22, S25, S26, S7, skipping bytes the pages predict, own curriculum (one "value of this byte" score) |
| Teacher | teacher-probability training, S23, S19 |
| Pages and tables | S20, S21, S12, S11, S13, S14 |
| Experts | S1, S2, S3, S6, S8 |
| Steps | S5, S24 |
| Invention | S9, S15-S18 (invention bench) |

Alternatives that do the same job race instead of stacking (successive halving: all get 20 minutes,
the better half get longer runs): S4, counter-trained ternary, ternary-native training, gradient-free
counter updates; D1's three splits likewise.
Credit: a bundle that wins gets leave-one-out (each member off in turn); a bundle that loses is split
in half once and both halves rerun, so one bad member cannot sink good ones. Every member ends with its
own measured result, so the team-test rule and the invention loop still apply per member.
Estimate (not measured): about 12-15 graphics-card hours instead of 35+.

## Speculative contestants (owner added all ten, 2026-12-13)

The owner asked for designs never tried before and added every one of these (S19-S26 added 2026-12-13, later). Each gets a cheap
screening run first (20 minutes, contest bench or GPU contest as fits), scored against the same
baseline; failures follow the invention loop below. Run one at a time under the light-load rule.

| # | Idea | First test | Measures |
|---|---|---|---|
| S1 | Evolving expert population: overloaded experts split into mutated copies, useless ones die, useful ones get more text | CPU bench, small population | score, and whether experts specialise by themselves |
| S2 | Prediction market instead of a router: experts bet credits on the next byte, losers go bankrupt | CPU bench, against a trained router | score, routing cost |
| S3 | Holographic experts: many experts superimposed in one weight block, each recalled with its key | GPU, 4 then 16 then 64 experts in one block | recall error and score per stored byte |
| S4 | Temperature per weight: changing weights stay precise, settled ones cool to ternary and freeze | GPU, against plain ternary training | score per memory used |
| S5 | Training against its own future self along a different path | GPU, small_pmm sized | score after equal compute |
| S6 | Belief sources: pages and experts record which texts changed them; exact removal of a source | CPU bench | cost of the record; does removing a source remove only its knowledge |
| S7 | Dreaming against itself: train on inputs where core, pages and experts disagree most | GPU, idle-time | score gain per idle hour |
| S8 | Mining its own patterns: repeated structure in pages and experts pulled out as shared skills | CPU, on a trained population | size saved, score change |
| S9 | Thinking in tiny programs: the core proposes programs in a small built-in language, the CPU runs them | reasoning bench (maths, logic) | reasoning score vs no programs |
| S10 | Optimising its own graphics-card code: variants tested for exact answers, fastest kept | needs the CUDA compiler (waits on gcc14) | speed gain, never a wrong answer |

| S11 | Variable-binding tables: contexts differing in one span merge into a template with linked slots | CPU bench | score on held-back text with unseen fills |
| S12 | Sleep consolidation: in idle time the tables teach a small dense network; the tables then keep only what it gets wrong | CPU bench, then with a trained core | score, table size over time |
| S13 | Factored tables multiplied: small tables each keyed on one aspect (word shape, role, topic, indentation) | CPU bench | score on unseen contexts |
| S14 | Meaning-based keys learned from the tables' own prediction agreement | CPU bench, against similarity_pages | score; gain over text-similarity keys |
| S15 | Verified novelty loop: ideas proposed, checked by code, proofs or simulation, and kept only if correct and far from anything in the model's pages | invention bench | verified-new ideas per hour |
| S16 | Concept collision: a problem routed through two experts that never work together, forcing cross-field analogies | invention bench | verified-new ideas vs normal routing |
| S17 | Assumption flipping: assumptions found in its pages are negated and the consequences tested | invention bench | verified-new ideas, share useful |
| S18 | Learned taste: a small critic trained on which past ideas later passed tests or helped, ranks new ideas before costly checks; ideas kept in a variety archive (best per kind) so it does not converge on one kind | invention bench | usefulness of kept ideas |
| S19 | Expert transplant: selected teacher experts (MIT/Apache licences) shrunk to our expert size and planted as starting points | GPU, against experts trained from scratch | expert score per training hour |
| S20 | Learn by writing: facts the model gets wrong go straight into pages at no training cost; the core trains only on patterns (overlaps the priority item "not training facts the pages already store") | GPU, with pages | core score per training hour |
| S21 | Sleep consolidation of pages: idle time squeezes the day's new pages back into the weights (pages version of S12) | GPU idle time | recall per GB, score |
| S22 | Teacher-agreement filter: train hardest where all teachers agree confidently and our core is wrong; skip text where teachers disagree | GPU, with saved teacher predictions | score per byte of data |
| S23 | Future-meaning targets: besides the next byte, predict the teacher's compressed summary of the next 64 bytes | GPU, with a teacher | score per training hour |
| S24 | Gradient forecaster: a tiny network learns from our past runs how weights move next, allowing bigger safe steps | GPU, small_pmm sized | score after equal compute |
| S25 | Scout model: a tiny copy trains first and finds which data lowers the loss; the core trains only on that | GPU | score per training hour, scout's cost included |
| S26 | Mistake ledger: wrongly predicted bytes are replayed until learned, then retired; easy text is seen once | GPU | score per training hour |
| C1 | Combined design, leave-one-out: every member (ssd_walker added) removed in turn | CPU bench | each design's team value next to its solo score |
| C2 | Combined design prunes itself: members whose mixer weight stays near zero are switched off | CPU bench | score and speed |
| D1 | Dense/sparse balance: the same budget split 80/20, 50/50, 20/80 between dense core and sparse memory | GPU | score per budget split |

Rules added 2026-12-13 (owner): a design that fails alone is tested in the combined team before it
is dropped, and kept as a team part if it helps there. New inventions that address a shortfall are
added to this table without waiting to be asked (the invention loop), and reported when added.
When a known fix fits the goal, each invented fix is scored against it on the same bench. If the
invented fix loses, up to two more invented fixes for the same shortfall are tried; only if all
three lose is the known fix used (owner, 2026-12-13).

Cloud rentals (owner, 2026-12-13, later): rented graphics cards may be used to speed up the project
wherever they help. Each rental (or a planned batch) is confirmed with the owner (machine, hours,
total) and logged in data/cloud/spending.csv.

Plan (owner, 2026-12-13): all 17 entries stay, each with the full
three-try rule; the contest runs on the owner's RTX 2060 (plus Kaggle's free cards once the owner
sets up an account), and building is paced within the owner's Claude plan, so it takes longer
instead of costing more. To save building effort, related entries are built together on shared
code: S11-S14 (table designs) as one build, C1 and C2 as settings of the combined design, S4 and
S5 on the same trainer changes. Results arrive most promising first.

Priority (owner, 2026-12-13): training-speed inventions and teacher learning go first, ahead of
every other entry: ternary-native training, counter-trained ternary, gradient-free counter updates,
own graphics-card code (needs gcc14), teacher-probability training for core and experts, and
data efficiency (skipping bytes the pages already predict, choosing the most learnable text,
reading bytes in chunks, repeating the best text, the model writing its own curriculum, and not
training facts the pages already store into the core).
Training never stops for lack of cloud time: when no rental runs, training continues on the
2060, on Kaggle's free cards and in CPU idle time, all within the home budget.
Starting expert pool for the first cloud run (owner confirmed 2026-12-13): about 50-100B parameters, grown as
soon as existing experts are well trained.

Order (after the priority entries): S12 first among S11-S14 (owner's pick of the most promising); S1, S2, S6 (CPU, can start now); S3, S4, S5, S7 (GPU, after the current baseline);
S8 after S1 has a population; S9 needs a core that can write text; S10 needs the CUDA compiler.

## Round 2 results (2026-12-13)

| Design | Result (2 MB held back) | Main finding |
|---|---|---|
| similarity_pages | 1.772 after 30 CPU-min (294 MB read) | learned word classes and topics add 0.028 at equal text; only 0.008 of that is learned similarity (random classes give the rest) |
| ssd_walker | 1.829 after 30 CPU-min (115 MB read) | SSD store at equal text (100 MB): RAM only 1.887, 0.5 GB 1.846, 2.6 GB 1.834; most of the gain in the first 0.5 GB, roughly logarithmic after; 6.5 times chunk_graph's CPU per byte, so it loses per CPU hour |

ssd_walker caveats: the store never passed 2.75 GB (filling 32 GB needs about 1.3 GB of text,
5-6 CPU hours), and every read came from the kernel's file cache, so real SSD read delays were not
tested. Its RAM indexes grow about 38 MB per GB of store, capping it near 20-30 GB within 2 GB RAM.

What round 2 showed: more stored counts help a little and with fast-falling returns; local
similarity helps a little. Neither closes the gap; generalisation needs a trained core (plan
from round 3 on).

## Reasoning bench (built 2026-12-13)

Text scores (bits per byte) do not show reasoning, so every model also gets a frozen reasoning
bench with exact, automatic grading. A model is any program that reads one prompt on stdin and
writes its answer on stdout, so the PMM (through its chat tool), a contest design or anything else
plugs in the same way.

- Make the frozen files once (not in git): `.tools/py/bin/python -I tools/make_reasoning_bench.py`
  writes `data/bench/reasoning/`. Settings, seeds and limits: `content/reasoning_bench.json`.
- Score: `.tools/py/bin/python -I tools/reasoning_bench.py --model-name NAME --model "COMMAND"
  [--parts maths,coding,logic,recall] [--per-level N]`. One row per part and level is appended to
  `data/bench/reasoning/results.csv`; every reply goes to `data/bench/reasoning/answers/`.
- Tests: `.tools/py/bin/python -m unittest discover -s tests` (sandbox, grading, generators,
  reference models).

| Part | Items | Graded by |
|---|---|---|
| maths: GSM8K main/test (MIT) | 1,319 | last number in the reply equals the final answer |
| coding: HumanEval (MIT) | 164 | the dataset's tests run on the reply's code in a bubblewrap sandbox |
| logic: chain puzzles (tools/make_puzzles.py's generator, modulo 100), 1, 2, 4, 8, 16 steps | 500 | last number |
| logic: age-ordering puzzles, 2, 4, 7, 11 facts | 400 | last puzzle person named |
| recall: 4 generated projects of about 400 KB; 1-hop and 2-hop facts at depths 0.02 to 0.98 | 40 | last number |

The sandbox (`tools/reasoning_sandbox.py`): every namespace unshared (no network, only `lo`),
read-only `/usr`, read-only root, private empty `/tmp` and home, no `/mnt` or user files; 10 CPU
seconds, 1 GB address space, 16 MB files, 64 extra processes, 20 s wall clock, all killed together.

| Model | maths | coding | logic chain | logic ordering | recall |
|---|---|---|---|---|---|
| perfect (stored answers; proves the grading) | 100% | 100% | 100% | 100% | 100% |
| random guesser | 0.5% | 0% | 0.8% (chance 1%) | 18.5% (chance 18.5%) | 0% |
| PMM pmm1 via pmm_chat, CPU (subset, see below) | 2 of 50 (luck) | 0 of 50 | 0 of 50 | 6 of 40 (chance 7.4 of 40) | not run |

PMM (checkpoint in `data/runs/pmm1`, temperature 0.05, 4 CPU threads): scored on the first 10
puzzles of each logic level and the first 50 maths and coding tasks, because each answer takes
4-25 s on the CPU. Its replies are repeated English phrases ("The number of letters is a simple
way..."), never an answer: it has had no reasoning or instruction data. Recall was not run: each
prompt is 400 KB, hours per question at this speed, and its attention sees only the last 512 bytes.
Both maths hits are luck: a number copied from the question, once "$20" cut to "$2" by the
600-byte reply limit. So the honest PMM reasoning score is zero.

Known limits: GSM8K and HumanEval are public, so a teacher model may have seen them (score teacher
data with that in mind); recall has only 4 questions per cell (noisy); 1-step chain puzzles are
also in the shape of the puzzle training text (only 2,600 different ones exist).

## The invention loop (owner, 2026-12-13; applies to both contests)

After every scored design or training method:
1. **Invent improvements** for it from what its numbers showed: ideas not tried before first
   (labelled new / new combination), plus any existing method that would improve it (labelled
   known). Each is screened cheaply, then kept or dropped by the numbers.
2. **When a design or method fails**, invent a new one that solves the same problem it was meant
   to solve, by a different route, using why it failed. The failure and its cause are written
   down first.
3. **Any other issue or inefficiency noticed** along the way (a bug, wasted time or memory, a
   slow tool, a flaw in the bench) is written down and fixed too, not only the main failure.
4. Screening first (short runs), full runs only for the promising.
5. Report each result, each invention, each fix and each failure to the owner as it lands.

## Issues noticed so far (2026-12-13)

| Issue | Status |
|---|---|
| Parallel LibTorch builds ran the PC out of RAM | fixed: one or two builds at 4 jobs, 4 GB kept free |
| Short training runs had no checkpoint, so the blow-up guard stopped them | fixed: 5-minute checkpoints in contest runs |
| PMM was scored on a different test slice than the designs | being fixed: scoring tool after the current LibTorch builds |
| chunk_graph, context_mixing and similarity_pages ignore the RAM limit setting | being fixed by the combined design's agent |
| ssd_walker's SSD reads all came from the file cache; real SSD delays were never measured | measured 2026-12-13 with tools/ssd_bench (direct reads, Crucial P310 QLC): one read at a time 62 us (16,000 reads/s), 64 in flight 255,000 reads/s. ssd_walker's 2.8 reads per byte one at a time would cost about 175 us per byte cold, about 30 times its cached speed: SSD designs must batch reads (many in flight), and SSD-backed designs are benched with direct reads from now on |
| similarity_pages copies chunk_graph's byte-level code | to fix: share it (no copied systems) |
| sparse_memory keeps two leftover tuning switches | to fix: fold into plain code |
| page_walker keeps its inner-step code, switched off by measurement | to fix: remove dead code (kept in git history) |

### Design-level issues (review, 2026-12-13)

| Issue | Fix planned |
|---|---|
| Too little training text for 1T of experts (about 11 GB of books now); most experts would stay untrained | finish the data pipeline; grow experts with the data; measure how much each expert learns |
| PG-19 is pre-1919 books: no modern talk, no code | finish the pipeline's mix (FineWeb-Edu, permissive code, maths) before any long run |
| Training-contest scores use about 200 KB of held-back text; noise near 0.03-0.06 is as large as the gaps between methods | final scores on a fixed, much larger held-back set; repeat runs for close calls |
| Reasoning is not measured yet | fixed: reasoning bench (above) |
| SSD wear from training experts and counters; real uncached SSD speed untested | fixed (rule): daily SSD write budget in docs/TRAINING_METHODS.md; cold-read speed measured (row above). The drive is QLC with no DRAM cache, so wear matters more: its rated lifetime writes must be read from the maker's sheet or smartctl (needs the owner's sudo) before setting the budget |
| Methods tested on a small model may not carry to 8B+ | fixed (rule): winners confirmed at about 4x and 16x the size before stacking |
| Experts chosen per task (hot-swap) and per word (fragmented core) with no rule for who decides | fixed: three timescales in docs/TRAINING_METHODS.md (task selector sets the menu and budget, byte selector chooses within it, never reads the SSD) |
