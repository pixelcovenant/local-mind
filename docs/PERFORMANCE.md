# Performance

Every number says where it was measured. "Owner PC" means measured on the owner's PC.
Nothing has been measured on a Minimum or Standard tier PC yet.

## The owner's PC (recorded 2026-12-12)

| Part | Value |
|---|---|
| CPU | AMD Ryzen 7 3700X, 8 cores, 16 threads, 32 MiB L3 |
| RAM | 32 GB (about 16 GB in use by other programs while measuring) |
| Graphics card | NVIDIA GeForce RTX 2060, 6 GB, driver 620.85.02 (2.4 GB and 33% in use by the desktop while measuring) |
| Project disk | Crucial P310 2 TB NVMe (QLC, no DRAM cache), btrfs, mounted at /mnt/data |
| Rated endurance | 440 TB written over the 5-year warranty (from published reviews, not read from the drive) |
| Wear so far | Not read: `smartctl` needs root. The owner can run `sudo smartctl -a /dev/nvme1n1` |
| System | CachyOS, Linux 7.3.7, GCC 16.2.1, Clang 23.1.5, CMake 4.5.1, Python 3.14.10 |

## SSD benchmark (owner PC, 2026-12-12)

`tools/build.sh bench`: 8 GiB test file of random data, 4 KiB reads with O_DIRECT (no file
cache), 10 seconds per test, desktop running. Each thread keeps one read in flight.

Settled runs (2 runs, the drive idle beforehand):

| Reads in flight | Reads/s | Median | p99 |
|---|---|---|---|
| 1 | 17,700 to 19,600 | 50 to 53 us | 64 to 109 us |
| 4 | 66,600 to 74,200 | 51 us | 84 to 234 us |
| 16 | 228,000 to 239,000 | 59 to 61 us | 129 to 153 us |
| 64 | 327,000 to 390,000 | 146 to 147 us | 465 to 1,097 us |

Simulated PMM step (12 rounds of 16 reads, each round waits for the one before, every read
from the SSD, no RAM cache, no maths):

| Run | Steps/s | Median step | p99 step |
|---|---|---|---|
| Right after writing the 8 GiB file | 266 | 2.3 ms | 14.5 ms |
| Settled, run 1 | 513 | 1.78 ms | 3.6 ms |
| Settled, run 2 | 535 | 1.75 ms | 3.4 ms |

What this means:
- At one step per word, **reading alone allows about 510 to 535 words/s** on this drive,
  against the 80 words/s target (12.5 ms per word). Reading uses about 1.9 ms of the
  12.5 ms, leaving about 10.5 ms for the dense parts. A RAM page cache would make it faster.
- **Right after heavy writing, reads halve and slow-downs reach 14.5 ms.** Night merges and
  training writes must not run while the owner is chatting.
- The benchmark spent most of its CPU time in the kernel (92 s system time for about 55 s
  total): one system call per read. Phase 1 should use io_uring to cut this.
- A 1-second run of the sanitizer build gave similar numbers (507 steps/s) and no errors.

### Under heavy CPU load (owner PC, 2026-12-12, later the same session)

While another program (IdlePop's `sim_tests`, about 11 of 16 threads busy) was running:

| Build | Steps/s | Median step |
|---|---|---|
| Sanitizer build, right after writing a 1 GiB file | 96 | 10.2 ms |
| Release build, 5 s | 11 | 91 ms |

The drive was almost idle at the time (checked in `/sys/block/nvme1n1/stat`), so the slowdown
is the CPU, not the SSD. The simulated step uses 16 reading threads that meet at a barrier
twice per round; when the cores are busy, threads wait to be scheduled.
What this means:
- **The step design must not depend on 16 threads being scheduled together.** Phase 1 should
  issue a round's reads from one thread with io_uring (many reads in flight, no barrier), and
  measure again under load.
- The earlier "right after writing" result (266 steps/s) may have been partly CPU load too.
  It is not known whether `sim_tests` was running then.
- Benchmarks to be trusted should be run with the PC otherwise idle, and the load recorded.

## PMM training on the owner's PC (2026-12-12)

First model (docs/DECISIONS.md, "first PMM build"): 8 layers, width 512, 210 million page values,
about 20 million 1.58-bit dense parameters, batch 8 x 512 bytes, 32-bit training on the RTX 2060.

| Measure | Value | Notes |
|---|---|---|
| Training speed | 17,200 to 18,600 bytes/s | 3-minute trial and the real run's first 2,000 steps |
| Bytes per day at that speed | about 1.55 GB | A week is about 11 GB, close to one pass over PG-19 |
| Graphics memory used by training | about 3.1 GB | Card total in use about 5.4 to 5.55 of 6 GB with the desktop |
| Graphics card | 97 to 99% busy, 76 C | Real run, 8 minutes in |
| Checkpoint size | about 1.0 GB | Hourly: about 24 GB of SSD writes a day |
| Held-back English after 7.6 minutes | 2.08 bits/byte | Started at 8 (random) |

Not measured yet: chat writing speed (the 80 words/s target). Chat recomputes the whole context
for every byte and has no chunker yet, so it will be far below target until those are built.

## Chat speed on the CPU (2026-12-12, pmm1 checkpoint at 7.7 training hours)

All of this ran while other programs on the PC (IdlePop simulation tests and builds, at a higher
CPU priority) kept the load average between 15 and 57 on 16 hardware threads. Every number is
therefore lower than on a quiet PC; a quiet re-measurement is still owed.

| Version | Bytes/s | Words/s (6 bytes a word) | Notes |
|---|---|---|---|
| Recompute everything each byte (first build) | about 20 | 3 | LibTorch, no cache |
| LibTorch, attention cache, SSD pages | 20 to 50 | 3 to 8 | ~1,200 small LibTorch operations per byte, a few microseconds each |
| Plain C++ engine, 1 thread | 180 to 250 | 30 to 41 | mind/chat_engine |
| Plain C++ engine, 4 threads, pages from the SSD only | 328 to 361 | 55 to 60 | 64 direct 4 KiB reads per byte, 0.9 ms of each byte |
| Plain C++ engine, 4 threads, warm RAM page cache | 397 to 410 | 66 to 68 | 0.8 rows per byte still from the SSD |
| Real chat (pmm_chat), 4 threads, 256 MB cache | 137 to 301 | 23 to 50 | Load varied between replies |
| 8 threads | 135 to 159 | 23 to 27 | Slower: the cores were busy with other programs |

Target: 80 words/s = about 480 bytes/s. **Not met yet** (best measured 68 words/s, under load).

Weight-multiply kernels for the whole dense model (22 matrices of 1536 x 512), one thread:

| Kernel | Time per byte |
|---|---|
| 1.58-bit, 2 bits per weight, lookup table (chosen) | 2.5 ms |
| 1.58-bit, 1 byte per weight, multiply-add | 3.8 ms |
| 32-bit floats (LibTorch) | 10.6 ms |

The 2-bit form wins because the whole dense model (4.4 MB) stays in the CPU cache; 32-bit weights
(70 MB) are limited by RAM speed.

SSD reads: btrfs only makes real direct reads when they are 4 KiB aligned; 1 KiB row reads were
silently served from the RAM file cache (measured 0.02 ms for 16 rows, impossible for the SSD).
Fixed by reading each row's whole 4 KiB block.
