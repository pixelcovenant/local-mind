// A hashed table of contexts. Each slot holds the bytes seen after one
// context and how often each was seen, for a fixed number of distinct bytes
// (the slot's capacity). Slots live in buckets of two neighbouring slots, so a
// lookup touches one place in memory.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace localmind::contest::chunk_graph {

// Read-only view of one slot: `used` (byte, count) pairs.
struct SlotView {
  const std::uint16_t* counts = nullptr;
  const std::uint8_t* symbols = nullptr;
  std::uint32_t used = 0;
};

class ContextTable {
 public:
  static constexpr std::size_t kNotFound = std::numeric_limits<std::size_t>::max();

  ContextTable(std::size_t slot_count_log2, std::size_t capacity)
      : capacity_(capacity),
        words_per_slot_(words_per_slot(capacity)),
        slot_mask_((std::size_t{1} << slot_count_log2) - 1),
        words_((slot_mask_ + 1) * words_per_slot_, 0) {}

  // Asks the processor to start loading the context's bucket, so the lookups
  // of all levels wait for memory at the same time instead of one by one.
  void prefetch(std::uint64_t hash) const {
    const auto* start = reinterpret_cast<const char*>(slot_words(first_slot_of(hash)));
    const std::size_t bucket_bytes = kSlotsPerBucket * words_per_slot_ * sizeof(std::uint16_t);
    for (std::size_t offset = 0; offset < bucket_bytes; offset += kCacheLineBytes) {
      __builtin_prefetch(start + offset);
    }
  }

  std::size_t find(std::uint64_t hash) const {
    const std::uint32_t check = check_of(hash);
    const std::size_t first = first_slot_of(hash);
    for (std::size_t slot = first; slot < first + kSlotsPerBucket; ++slot) {
      if (check_at(slot) == check) {
        return slot;
      }
    }
    return kNotFound;
  }

  // Finds the context's slot or takes over the less used slot of its bucket.
  // A slot in use is taken only after it has lost as many such contests as
  // it has been used, so well-used contexts survive a stream of one-off ones.
  // Returns kNotFound while the weaker slot holds on.
  std::size_t find_or_create(std::uint64_t hash) {
    const std::size_t existing = find(hash);
    if (existing != kNotFound) {
      return existing;
    }
    const std::size_t first = first_slot_of(hash);
    const std::size_t victim = priority_at(first) <= priority_at(first + 1) ? first : first + 1;
    if (check_at(victim) != 0 && priority_at(victim) > 0) {
      --slot_words(victim)[kPriorityWord];
      return kNotFound;
    }
    if (check_at(victim) == 0) {
      ++occupied_slots_;
    }
    std::uint16_t* header = slot_words(victim);
    std::fill(header, header + words_per_slot_, std::uint16_t{0});
    const std::uint32_t check = check_of(hash);
    header[kCheckLowWord] = static_cast<std::uint16_t>(check & 0xFFFFu);
    header[kCheckHighWord] = static_cast<std::uint16_t>(check >> 16);
    return victim;
  }

  // Counts one more `symbol` in the slot and returns its count before.
  std::uint32_t add(std::size_t slot, std::uint8_t symbol) {
    std::uint16_t* header = slot_words(slot);
    std::uint16_t* counts = header + kHeaderWords;
    std::uint8_t* symbols = symbols_of(header);
    if (header[kPriorityWord] < std::numeric_limits<std::uint16_t>::max()) {
      ++header[kPriorityWord];
    }
    const std::uint32_t used = header[kUsedWord];
    for (std::uint32_t index = 0; index < used; ++index) {
      if (symbols[index] != symbol) {
        continue;
      }
      const std::uint32_t before = counts[index];
      if (before + 1 >= kCountLimit) {
        halve_counts(counts, used);
      }
      ++counts[index];
      return before;
    }
    if (used < capacity_) {
      symbols[used] = symbol;
      counts[used] = 1;
      header[kUsedWord] = static_cast<std::uint16_t>(used + 1);
      return 0;
    }
    // Full: the rarest byte gives its place to the new one.
    const std::uint16_t* rarest = std::min_element(counts, counts + used);
    const std::size_t rarest_index = static_cast<std::size_t>(rarest - counts);
    symbols[rarest_index] = symbol;
    counts[rarest_index] = 1;
    return 0;
  }

  SlotView view(std::size_t slot) const {
    const std::uint16_t* header = slot_words(slot);
    SlotView result;
    result.counts = header + kHeaderWords;
    result.symbols = reinterpret_cast<const std::uint8_t*>(header + kHeaderWords + capacity_);
    result.used = static_cast<std::uint32_t>(header[kUsedWord] & kUsedMask);
    return result;
  }

  bool is_full(std::size_t slot) const { return view(slot).used >= capacity_; }

  // Fills an empty slot with the counts of a context moved here from elsewhere.
  void fill_from(std::size_t slot, const SlotView& source) {
    std::uint16_t* header = slot_words(slot);
    std::uint16_t* counts = header + kHeaderWords;
    std::uint8_t* symbols = symbols_of(header);
    const std::uint32_t used = std::min<std::uint32_t>(source.used, static_cast<std::uint32_t>(capacity_));
    std::uint32_t total = 0;
    for (std::uint32_t index = 0; index < used; ++index) {
      counts[index] = source.counts[index];
      symbols[index] = source.symbols[index];
      total += source.counts[index];
    }
    header[kUsedWord] = static_cast<std::uint16_t>(used);
    header[kPriorityWord] = static_cast<std::uint16_t>(std::min<std::uint32_t>(total, std::numeric_limits<std::uint16_t>::max()));
  }

  // Marks a slot whose context now lives in a wider table. The mark keeps the
  // slot from being taken over, so the context stays reachable.
  void mark_moved(std::size_t slot) {
    std::uint16_t* header = slot_words(slot);
    header[kUsedWord] = kMovedFlag;
    header[kPriorityWord] = std::numeric_limits<std::uint16_t>::max();
  }

  bool is_moved(std::size_t slot) const { return (slot_words(slot)[kUsedWord] & kMovedFlag) != 0; }

  // Empties a slot but keeps its context, for a moved context the wider table lost.
  void clear(std::size_t slot) {
    std::uint16_t* header = slot_words(slot);
    std::fill(header + kUsedWord, header + words_per_slot_, std::uint16_t{0});
  }

  std::size_t memory_bytes() const { return words_.size() * sizeof(std::uint16_t); }
  // What a table of this size will take, before it is made.
  static std::size_t memory_bytes_for(std::size_t slot_count_log2, std::size_t capacity) {
    return (std::size_t{1} << slot_count_log2) * words_per_slot(capacity) * sizeof(std::uint16_t);
  }
  std::size_t occupied_slots() const { return occupied_slots_; }
  std::size_t slot_count() const { return slot_mask_ + 1; }

 private:
  static constexpr std::size_t kSlotsPerBucket = 2;
  static constexpr std::size_t kCacheLineBytes = 64;
  static constexpr std::size_t kCheckLowWord = 0;
  static constexpr std::size_t kCheckHighWord = 1;
  static constexpr std::size_t kUsedWord = 2;
  static constexpr std::size_t kPriorityWord = 3;
  static constexpr std::size_t kHeaderWords = 4;
  // Set in the used word of a slot whose context moved to a wider table.
  static constexpr std::uint16_t kMovedFlag = 0x8000;
  static constexpr std::uint16_t kUsedMask = 0x7FFF;

  // Header, then a count per byte, then the bytes themselves two to a word.
  static std::size_t words_per_slot(std::size_t capacity) { return kHeaderWords + capacity + (capacity + 1) / 2; }
  // Counts are halved before they overflow 16 bits; the ratios stay.
  static constexpr std::uint32_t kCountLimit = 65000;

  static std::uint32_t check_of(std::uint64_t hash) {
    // Zero marks an empty slot, so a real check is never zero.
    return static_cast<std::uint32_t>(hash >> 32) | 1u;
  }

  std::size_t first_slot_of(std::uint64_t hash) const {
    return static_cast<std::size_t>(hash) & slot_mask_ & ~(kSlotsPerBucket - 1);
  }

  std::uint32_t check_at(std::size_t slot) const {
    const std::uint16_t* header = slot_words(slot);
    return static_cast<std::uint32_t>(header[kCheckLowWord]) | (static_cast<std::uint32_t>(header[kCheckHighWord]) << 16);
  }

  std::uint16_t priority_at(std::size_t slot) const { return slot_words(slot)[kPriorityWord]; }

  std::uint16_t* slot_words(std::size_t slot) { return words_.data() + slot * words_per_slot_; }
  const std::uint16_t* slot_words(std::size_t slot) const { return words_.data() + slot * words_per_slot_; }
  std::uint8_t* symbols_of(std::uint16_t* header) const {
    return reinterpret_cast<std::uint8_t*>(header + kHeaderWords + capacity_);
  }

  static void halve_counts(std::uint16_t* counts, std::uint32_t used) {
    for (std::uint32_t index = 0; index < used; ++index) {
      counts[index] = static_cast<std::uint16_t>((counts[index] + 1u) / 2u);
    }
  }

  std::size_t capacity_;
  std::size_t words_per_slot_;
  std::size_t slot_mask_;
  std::vector<std::uint16_t> words_;
  std::size_t occupied_slots_ = 0;
};

}  // namespace localmind::contest::chunk_graph
