// Tables of bit counters for the byte tree. A byte is predicted as 8 binary
// decisions; node 1 is the first bit, and after a bit the node becomes
// node * 2 + bit, so nodes 1..255 cover every partial byte.
//
// Both tables split a byte into its high and low nibble. The 15 counters
// of one nibble tree sit together (NibbleCounters), so a context needs one
// group for its high nibble and one per low nibble actually seen.
// DirectNodeTable: one full page (high nibble plus all 16 low nibbles) per
// context, for the small contexts (order 0, 1, 2) that are indexed directly.
// HashedNibbleTable: for large contexts. One 64-byte bucket per nibble
// group, found by the context hash (and the high nibble, for low groups).
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contest/designs/context_mixing/bit_counter.h"

namespace localmind::contest::context_mixing {

constexpr std::size_t kNodeCount = 256;
constexpr int kBitsPerByte = 8;
constexpr int kBitsPerNibble = 4;
constexpr std::size_t kNibbleNodes = 15;
constexpr std::size_t kNibbleValues = 16;

using NibbleCounters = std::array<BitCounter, kNibbleNodes>;
// Stretched probability for every byte-tree node, 0 where a model knows nothing.
using NodeStretches = std::array<float, kNodeCount>;

// Byte-tree node of a node in a nibble tree (local node 1..15). The high
// nibble's tree is the top of the byte tree; a low nibble's tree hangs
// below node 16 + high nibble.
inline std::size_t high_nibble_node(std::size_t local) { return local; }
inline std::size_t low_nibble_node(std::size_t high_nibble, std::size_t local) {
  const int depth = std::bit_width(local) - 1;
  const std::size_t offset = local - (std::size_t{1} << depth);
  return ((kNibbleValues + high_nibble) << depth) + offset;
}

inline void update_nibble(NibbleCounters& counters, std::size_t nibble, const CounterRates& rates) {
  std::size_t local = 1;
  for (int shift = kBitsPerNibble - 1; shift >= 0; --shift) {
    const int bit = static_cast<int>((nibble >> shift) & 1U);
    rates.update(counters[local - 1], bit);
    local = local * 2 + static_cast<std::size_t>(bit);
  }
}

inline std::uint64_t mix_hash(std::uint64_t value) {
  value ^= value >> 33;
  value *= 0xff51afd7ed558ccdULL;
  value ^= value >> 33;
  value *= 0xc4ceb9fe1a85ec53ULL;
  value ^= value >> 33;
  return value;
}

inline std::uint64_t combine_hash(std::uint64_t seed, std::uint64_t value) {
  return mix_hash(seed * 0x9e3779b97f4a7c15ULL + value + 1);
}

class DirectNodeTable {
 public:
  explicit DirectNodeTable(std::size_t context_count) : pages_(context_count) {}

  const NibbleCounters* high_nibble(std::uint64_t context) const { return &pages_[context][0]; }
  const NibbleCounters* low_nibble(std::uint64_t context, std::size_t high_nibble) const {
    return &pages_[context][1 + high_nibble];
  }

  void update(std::uint64_t context, std::uint8_t byte, const CounterRates& rates) {
    Page& page = pages_[context];
    const std::size_t high_nibble = byte >> kBitsPerNibble;
    update_nibble(page[0], high_nibble, rates);
    update_nibble(page[1 + high_nibble], byte & 0x0FU, rates);
  }

  std::size_t size_bytes() const { return pages_.size() * sizeof(Page); }

 private:
  using Page = std::array<NibbleCounters, 1 + kNibbleValues>;
  std::vector<Page> pages_;
};

struct alignas(64) NibbleBucket {
  std::uint16_t check = 0;
  // Which high nibbles have had a low-nibble bucket, so predict() skips
  // looking for the ones that were never seen in this context.
  std::uint16_t seen_high_nibbles = 0;
  NibbleCounters counters{};
};
static_assert(sizeof(NibbleBucket) == 64, "a bucket should fill one cache line");

class HashedNibbleTable {
 public:
  explicit HashedNibbleTable(int index_bits)
      : buckets_(std::size_t{1} << index_bits), index_mask_((std::uint64_t{1} << index_bits) - 1) {}

  // nullptr where the context (or this nibble in it) was never seen.
  const NibbleCounters* high_nibble(std::uint64_t context_hash) const {
    const NibbleBucket* high = find(context_hash);
    if (high == nullptr) {
      return nullptr;
    }
    return &high->counters;
  }

  const NibbleCounters* low_nibble(std::uint64_t context_hash, std::size_t high_nibble) const {
    const NibbleBucket* high = find(context_hash);
    if (high == nullptr || (high->seen_high_nibbles & (1U << high_nibble)) == 0) {
      return nullptr;
    }
    const NibbleBucket* low = find(low_bucket_hash(context_hash, high_nibble));
    if (low == nullptr) {
      return nullptr;
    }
    return &low->counters;
  }

  void update(std::uint64_t context_hash, std::uint8_t byte, const CounterRates& rates) {
    const std::size_t high_nibble = byte >> kBitsPerNibble;
    NibbleBucket& high = find_or_replace(context_hash);
    high.seen_high_nibbles = static_cast<std::uint16_t>(high.seen_high_nibbles | (1U << high_nibble));
    update_nibble(high.counters, high_nibble, rates);
    NibbleBucket& low = find_or_replace(low_bucket_hash(context_hash, high_nibble));
    update_nibble(low.counters, byte & 0x0FU, rates);
  }

  std::size_t size_bytes() const { return buckets_.size() * sizeof(NibbleBucket); }

 private:
  static constexpr int kCheckBits = 16;

  static std::uint64_t low_bucket_hash(std::uint64_t context_hash, std::size_t high_nibble) {
    return combine_hash(context_hash, high_nibble);
  }

  static std::uint16_t check_of(std::uint64_t hash) { return static_cast<std::uint16_t>(hash & 0xFFFF); }

  // Two neighbouring buckets (one 128-byte pair) can hold a context.
  std::size_t pair_start(std::uint64_t hash) const {
    return static_cast<std::size_t>((hash >> kCheckBits) & index_mask_ & ~std::uint64_t{1});
  }

  const NibbleBucket* find(std::uint64_t hash) const {
    const std::size_t start = pair_start(hash);
    const std::uint16_t check = check_of(hash);
    for (std::size_t slot = start; slot < start + 2; ++slot) {
      if (buckets_[slot].check == check) {
        return &buckets_[slot];
      }
    }
    return nullptr;
  }

  // On a miss, the less used of the pair (fewest visits of its first node)
  // gives way, which keeps frequent contexts and drops one-off ones.
  NibbleBucket& find_or_replace(std::uint64_t hash) {
    const std::size_t start = pair_start(hash);
    const std::uint16_t check = check_of(hash);
    for (std::size_t slot = start; slot < start + 2; ++slot) {
      if (buckets_[slot].check == check) {
        return buckets_[slot];
      }
    }
    std::size_t victim = start;
    if (buckets_[start + 1].counters[0].count < buckets_[start].counters[0].count) {
      victim = start + 1;
    }
    buckets_[victim] = NibbleBucket{};
    buckets_[victim].check = check;
    return buckets_[victim];
  }

  std::vector<NibbleBucket> buckets_;
  std::uint64_t index_mask_;
};

}  // namespace localmind::contest::context_mixing
