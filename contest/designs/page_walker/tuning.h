#pragma once

// Every number that shapes the page walker, in one place, so a tuning run
// changes one line. Measured effects (held-back bits/byte, contest bench,
// 2026-12-13) are noted where a value was tested against another.

#include <cstddef>
#include <cstdint>

namespace localmind::contest::page_walker {

// Page store. One page is one cache line; pages are found in buckets of a
// few neighbours so a new page can push out the weakest one nearby.
// 32-byte pages with 12 votes (twice as many pages) scored 1.8205 against
// 1.7577 for these, both 300 s.
constexpr std::size_t kPageBytes = 64;
constexpr std::size_t kVotesPerPage = 28;
constexpr std::size_t kPagesPerBucket = 4;
// Share of the RAM limit given to pages; the rest covers the bench, the
// mixer and the reading buffers.
constexpr double kPageShareOfRam = 0.8;
// A context of 2 to 7 bytes gets a new page only when the context one byte
// shorter has a page of at least this total strength (zero: always). Even at 40 MB read
// (1.7684 against 1.7691 without the rule); kept because it keeps the full
// store for contexts that recur.
constexpr std::uint32_t kShorterStrengthForNewPage = 2;
// A byte vote saturates here; then every vote on the page is halved, which
// keeps old evidence from freezing the page.
constexpr std::uint32_t kMaxVoteStrength = 255;

// Byte reader: how far back the shifted copy of the state reaches.
constexpr std::size_t kRememberedBytes = 12;
constexpr std::size_t kLongestChain = 7;

// Working memory reaches back this many bytes: the same 512-byte context
// the current model (PMM) sees. 2.0743 with it against 2.0969 without (6 MB
// read).
constexpr std::uint64_t kWorkingWindowBytes = 512;

// Vote mixer.
// Whether the mixer keeps a weight set per length of the longest context
// that has a page: 2.0714 with, 2.0856 without (6 MB read).
constexpr bool kWeightsByContextLength = true;
// Whether it also keeps one per kind of the last byte (letter, space, ...):
// 1.7691 with, 1.7820 without (40 MB read).
constexpr bool kWeightsByByteKind = true;
// A byte vote of strength s counts as log(1 + s / kVotePrior): small
// strengths stay modest, large strengths grow slowly. Tried 0.4, 0.15, 0.05
// and 0.02; each smaller value was better (2.071 to 2.047 at 6 MB, then
// 1.7690 to 1.7679 at 40 MB).
constexpr double kVotePrior = 0.02;
constexpr double kInitialWeight = 0.3;
constexpr double kInitialShareWeight = 0.5;
// 0.006: 2.0629, 0.002: 2.0312, 0.0007: 2.0280 (6 MB read).
constexpr double kWeightLearningRate = 0.0007;
constexpr double kBiasLearningRate = 0.002;
// Bytes learned at full rate; after them the mixer's rate falls as
// 1 / sqrt(bytes learned). Stopping after 71.2 MB against 72.0 MB of the
// same text: steady rate 1.7645 / 1.7409, 4 MB 1.7442 / 1.7333, 1 MB 1.7407.
constexpr std::uint64_t kSettleBytes = 1'000'000;
// Keeps every byte strictly possible even when the votes are lopsided.
constexpr double kUniformShare = 1e-6;

// Inner steps: when the most likely byte is below this probability, the
// state takes one more step through pages addressed by its own guesses.
// Measured: always 2.0743, below 0.35 2.0714, never 2.0717 (6 MB read);
// below 0.35 1.7684 against never 1.7690 (40 MB read), at about a third
// more time per byte. Off, so the time goes into reading more text.
constexpr double kInnerStepConfidence = 0.0;
constexpr std::size_t kGuessesKept = 2;

}  // namespace localmind::contest::page_walker
