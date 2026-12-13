#pragma once

// Every number that shapes ssd_walker, in one place. Measured effects
// (held-back bits/byte, contest bench, 2026-12-13) are noted where a value
// was tested against another.

#include <array>
#include <cstddef>
#include <cstdint>

#include "contest/designs/chunk_graph/growing_context_table.h"

namespace localmind::contest::ssd_walker {

// ---- Cold store on the SSD -------------------------------------------------
// The most the cold store may hold on the SSD. When its runs grow past this,
// they are merged into one and the least-seen contexts are dropped.
// Same 100 MB of text, 2 MB held back (store size reached in brackets):
// RAM only 1.8865, 0.5 GB (0.43) 1.8462, 1 GB (0.81) 1.8447,
// 2 GB (2.05) 1.8369, 16 GB (2.60, never full) 1.8343. 100 MB of text
// fills about 2.6 GB, so larger limits change nothing at this much text.
constexpr std::uint64_t kColdStoreBytes = std::uint64_t{16} << 30;
// After a pruning merge the store holds about this share of kColdStoreBytes,
// so pruning (which rewrites the whole store) happens rarely.
constexpr double kPruneTargetShare = 0.75;
// The SSD is read and written in pages of this size.
constexpr std::size_t kPageBytes = 4096;
// A context group larger than this loses its least-seen contexts, which
// bounds one anchor's read to this many bytes per run.
constexpr std::size_t kMaxGroupBytes = 4 * kPageBytes;
// Tiered merging: this many runs of one tier are merged into one run of the
// next tier. Larger means fewer rewrites but more runs to look in.
constexpr std::size_t kRunsPerTier = 4;
// Bloom filter bits per anchor in each run; lets a lookup skip runs that do
// not hold the anchor without reading the SSD.
constexpr std::size_t kBloomBitsPerAnchor = 6;
constexpr std::size_t kBloomProbes = 3;
// Sequential reads and writes of merges go through buffers of this size.
constexpr std::size_t kStreamBufferBytes = std::size_t{1} << 20;

// ---- Hot tier in RAM -------------------------------------------------------
constexpr std::size_t kHotTableBytes = std::size_t{768} << 20;
// Wide records, for contexts that meet more than 16 different next bytes.
constexpr std::size_t kHotWideBytes = std::size_t{128} << 20;
// The hot tier spills when this share of its records is in use ...
constexpr double kSpillAtFill = 0.85;
// ... and then moves out about this share of all records, the least recently used.
constexpr double kSpillShare = 0.30;
// Records remember the time of their last use in steps of this many bytes read.
constexpr std::uint64_t kBytesPerEpoch = 1 << 14;
// Anchors whose records are all in RAM; forgetting one only costs a read.
constexpr std::size_t kHotAnchorSlotsLog2 = 22;

// ---- Byte levels kept in RAM -----------------------------------------------
// The same tables as chunk_graph for byte orders 0 to 6; longer contexts live
// in the anchored levels below.
constexpr std::array<chunk_graph::GrowingTableSpec, 7> kRamOrderTables{{
    {1, 128, 1, 256},    // order 0
    {14, 128, 10, 256},  // order 1
    {17, 128, 12, 256},  // order 2
    {19, 16, 15, 128},   // order 3
    {21, 12, 17, 96},    // order 4
    {22, 8, 18, 64},     // order 5
    {22, 6, 19, 48},     // order 6
}};

// ---- Anchored levels in the two-tier store ---------------------------------
// The text is cut into chunks as chunk_graph does: a chunk ends before a byte
// whose most likely value has under this probability.
constexpr double kOpenChoiceProbability = 0.8;

// An anchored level's context is (its anchor, the bytes of the current chunk
// so far). A chunk-start anchor is fixed for the whole chunk, so all its
// contexts are stored together and one SSD read at the chunk's start serves
// every byte of the chunk. A last-bytes level is chunk_graph's fixed byte
// order: its anchor moves on every byte.
enum class AnchorKind { kLastBytes, kChunksBeforeChunk };

struct AnchoredLevelSpec {
  AnchorKind kind;
  // Bytes or chunks that form the anchor.
  std::size_t length;
};

// Each last-bytes level has its own anchor (the whole context). Sharing one
// anchor (the newest 7 bytes) among orders 7 to 10 cut the filter entries but
// made each group read far larger: 50 MB took over 17 CPU minutes against 9.

// In smoothing order, the least specific first. Last-bytes levels extend the
// byte chain above order 6; chunk levels sit on top, as in chunk_graph.
// Tried before records could grow past 16 bytes (50 MB read, 2 MB held back):
// anchors of the 5 and 9 bytes before the chunk in place of orders 7 to 10
// scored 1.9087 against 1.9183.
constexpr std::array<AnchoredLevelSpec, 7> kAnchoredLevels{{
    {AnchorKind::kLastBytes, 7},
    {AnchorKind::kLastBytes, 8},
    {AnchorKind::kLastBytes, 9},
    {AnchorKind::kLastBytes, 10},
    {AnchorKind::kChunksBeforeChunk, 1},
    {AnchorKind::kChunksBeforeChunk, 2},
    {AnchorKind::kChunksBeforeChunk, 3},
}};

// ---- Mixer -----------------------------------------------------------------
constexpr double kMixerLearningRate = 0.02;
constexpr double kMixerMinimumWeight = 1e-4;
constexpr std::array<double, 3> kConfidenceLimits{2.0, 4.0, 16.0};
// page_walker kept a weight set per kind of the last byte (letter, space,
// ...): 1.7691 with, 1.7820 without at 40 MB read.
constexpr bool kWeightsByByteKind = true;
constexpr std::size_t kByteKinds = 6;

// Discounts are re-estimated this often (in learned bytes).
constexpr std::uint64_t kDiscountRefreshBytes = 1 << 16;

}  // namespace localmind::contest::ssd_walker
