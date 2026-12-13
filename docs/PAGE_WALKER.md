# Page Walker: a model that thinks and learns in SSD pages

Draft design, 2026-12-13, for the owner's review. Nothing here is built or proven yet.

## The two goals (owner's requirements, in this order)

1. **Different from current AI.** No dense core multiplied for every byte, no backpropagation,
   no separate training phase. Thinking is walking through pages; learning is editing the pages
   just used.
2. **Ability like a 1T-parameter model, running light on a consumer PC.**
   - Light is a hard requirement with numbers (see Budgets). The model never takes the PC over.
   - 1T-level ability is the target, not a promise: no one has reached it on consumer hardware.
     It is measured with the frozen test suite against known models, and reported as it is.

## Why the current model (PMM) does not meet goal 1

PMM is a transformer with memory layers trained by backpropagation: close to published work
(memory layers, product-key memory) and the same kind of machine as every current model. Its
pages hold facts; its dense core does the thinking; its cost to train grows with the core.

## The idea in one paragraph

The model's whole state is a **sparse code**: a few hundred active "bits" out of millions. Each
step, groups of active bits form **addresses**; each address names a **page** on the SSD. A page
holds votes: which bits should be active next, and which byte comes next. The votes of the few
pages read are added up; the strongest win and become the next state. Writing a reply is
repeating this. Harder problems take more steps (inner steps that write no byte), so **depth
comes from walking more pages, not from a bigger network**. Learning is local: after each
byte, the pages just read are nudged toward what actually happened, and when nothing fits, a new
page is created. There is no dense core and no gradient through a network.

## Parts

| Part | What it is | Where it lives |
|---|---|---|
| State | about 200 active bits out of 4 million possible (0.005% dense) | CPU cache |
| Addresser | turns the state into page addresses: hashes of small groups of active bits (pairs and triples), so pages respond to combinations, not single bits | code, no weights |
| Pages | 4 KB each: a list of (bit, strength) votes for the next state and (byte, strength) votes for the next byte, plus a use count and a last-used time | SSD, hot pages cached in RAM |
| Byte reader | each input byte switches on a fixed random set of bits mixed with a shifted copy of the current state, so the same byte in a different context gives a different code | code, no weights |
| Step budget | how many inner steps may run before a byte must be written | setting |

## One step

1. Form addresses from the active bits (a fixed number per step, e.g. 32 groups).
2. Read those pages (one batch of SSD reads through io_uring; cached pages come from RAM).
3. Add up their votes. The top 200 bits become the next state; the byte votes give the
   probabilities of the next byte.
4. If the byte votes are confident, write the byte. If not and the step budget allows, take an
   inner step: the state moves on without writing, which lets the model chain lookups
   ("think") before answering.

## Learning (local, during use)

After the true next byte and the next input are known:
- Pages that voted for the right byte gain strength for it; pages that voted wrongly lose some.
- Pages whose bit votes matched the next state are strengthened the same way.
- If no page matched well (a new situation), a new page is written at a fresh address from the
  state and what followed.
- Pages that are rarely used and weak are merged or removed during the night cycle, so the
  memory grows with what is learned, not with time.

Every update touches only the pages read this step, so learning costs about the same as reading.

## Budgets (hard limits, measured, never exceeded)

| Resource | Chat | Learning in the background |
|---|---|---|
| CPU | at most 2 cores | 1 core, lowest priority, pauses when the owner is busy |
| RAM | at most 2 GB (page cache included) | same |
| SSD reads | at most 32 page reads per step | same |
| SSD writes | batched, at most a set amount per day (SSD wear) | same |
| Graphics card | not needed | optional, never required |

## How it is judged

- **Fair contest with PMM:** same CPU time, same text, same held-back English test, scored in
  bits per byte. Then chat samples side by side.
- **Does size become ability?** Run with 1 GB, 10 GB and 100 GB of pages; if scores improve
  clearly with size at the same steps per byte, goal 2 is on track. If they flatten, that is the
  honest answer and is reported.
- **Light:** CPU, RAM and SSD use logged during every test against the budgets.

## Honest risks

- Close relatives (Kanerva's sparse distributed memory, Numenta's sparse codes, Tsetlin
  machines, very large n-gram tables) learned quickly but stayed far behind backpropagation
  networks at language. The new parts here are multi-step walking, combination addressing and
  page creation; whether they close the gap is unknown.
- The hand-set start (counting into pages) lost to backpropagation in our own test.
- Local learning can get stuck on habits; the votes need decay and competition to keep learning.
- If the prototype loses badly, the report says so and lists what was learned, with options.

## Plan

1. Owner reviews this design.
2. A minimal prototype in plain C++ on the CPU (no LibTorch): byte reader, addresser, pages in
   RAM first, then on the SSD; local learning; inner steps.
3. The contest with PMM on the same English text, then the size test.
4. Report with numbers either way.
