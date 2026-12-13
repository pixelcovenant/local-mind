# Prior work: what is new in the PMM and what is not

Written in Phase 0 (2026-12-12) from web searches. The papers were found and
summarized, not read in full. Read the papers before relying on any number here.

## Already published (not new)

| Idea in the PMM | Published as | What it shows |
|---|---|---|
| A memory read and written by address | Kanerva, *Sparse Distributed Memory* (1988) | The basic idea of content-addressed memory. |
| Product-key addressing (two half-key tables) | Lample et al., *Large Memory Layers with Product Keys* (2019, arXiv 1907.05242) | Millions of memory slots searched cheaply. |
| Attention approximates sparse distributed memory | Bricken and Pehlevan (2021) | Links today's attention to Kanerva memory. |
| Memory layers in place of feed-forward layers, at scale | Berges et al., Meta FAIR, *Memory Layers at Scale* (arXiv 2412.09764, ICML 2025) | Up to 128B memory parameters on 8B base models. Beats dense models with twice the compute and matched MoE. **Gains largest on factual tasks**, and larger early in training. |
| Hashed n-gram lookup memory, kept outside graphics memory | DeepSeek, *Conditional Memory via Scalable Lookup* ("Engram", arXiv 2601.07372, January 2026) | N-gram embeddings found by hashing, as a second kind of sparsity next to MoE. A 100B-parameter table held in host RAM costs under 3% speed. Reports a U-shaped best split between computation and memory. |
| Model weights kept on flash and read as needed | Apple, *LLM in a Flash* (arXiv 2312.11514, ACL 2024); M2Cache (arXiv 2410.14740) | Runs dense models up to about twice the size of RAM by reading only the needed weights. Reads of 32 KiB or more across many threads work best. |
| Writing programs directly into network weights | DeepMind, *Tracr* (arXiv 2301.05062, 2023); *Tracr-Injection* (arXiv 2505.10719) | Weights computed from programs with no training. The second paper distills such programs into pretrained models. |

## What still appears to be new (unconfirmed; no paper found yet)

- A model whose knowledge lives almost entirely in page memory **on the SSD** (not RAM),
  with only small dense parts in RAM. Engram and Memory Layers keep their tables in RAM
  or graphics memory, and attach them to an otherwise normal network.
- **Learning by editing only the pages that were read**, collected in a RAM notebook during
  the day and merged into the SSD during sleep, with an undo log and an SSD wear budget.
- **Growth by splitting pages**, starting from a small memory and growing toward 1 trillion
  values only where learning needs it.
- Starting the memory **filled by counting** plus hand-written circuits, then training on top.
  This combination is close to Engram plus Tracr, so it is only a modest extension.

## What this changes in the plan

1. **The core risk is confirmed, not removed.** Memory Layers found the biggest gains on facts.
   The PMM must show in Phase 1 that it learns English and conversation, not only facts.
   This is the reason for the Phase 1 decision point.
2. **Adopt Engram's input-addressed trick for the first layers.** When a layer's addresses
   come straight from the input bytes (hashed n-grams), the pages can be fetched *before*
   they are needed, so those layers drop out of the chain of waiting rounds. Only deeper
   layers, whose addresses depend on the thinking state, wait on each other.
3. **Engram's U-shaped split** suggests there is a best balance between dense parts and
   memory. Phase 1 should measure the PMM's balance, not assume "all memory" is best.
4. **Larger reads may beat 4 KiB pages** (LLM in a Flash). Phase 1 should compare 4, 16 and
   32 KiB pages.

## Sources

- https://arxiv.org/abs/1907.05242
- https://arxiv.org/abs/2412.09764
- https://arxiv.org/html/2601.07372v1 and https://github.com/deepseek-ai/Engram
- https://arxiv.org/abs/2312.11514
- https://arxiv.org/html/2410.14740v2
- https://arxiv.org/abs/2301.05062
- https://arxiv.org/html/2505.10719v3

## Looped (recurrent-depth) models (added 2026-12-12)

Reusing the same layers several times per step lets a model compute more without more weights:
the Universal Transformer (Dehghani et al., 2018) and recurrent-depth models such as Geiping et
al., 2025 ("Scaling up test-time compute with latent reasoning"). The latter train with a random
number of passes, stop early per token when the state stops changing, and let a token that
stopped early lend its last pass's attention keys to later passes. Our looped core
(`loop_*` settings) follows those three ideas; it does not yet feed the input into every pass.
