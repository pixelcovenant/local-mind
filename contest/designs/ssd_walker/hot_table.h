#pragma once

// The hot tier: anchored contexts held in RAM. A record is one context, named
// by its anchor and a check value of the chunk bytes after the anchor, with
// the bytes seen after it and their counts. Records sit in buckets of eight
// neighbours (see Place). Nothing is pushed out on insertion; instead, when
// the table fills, the least recently used records are spilled to the cold
// store in one batch. Like chunk_graph's growing slots, a record starts with
// room for 16 different next bytes and moves to a wide record (64) when it
// meets more.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "contest/designs/chunk_graph/context_table.h"
#include "contest/designs/chunk_graph/hashing.h"

namespace localmind::contest::ssd_walker {

constexpr std::size_t kNarrowSymbols = 16;
constexpr std::size_t kWideSymbols = 64;

// One context; exactly one cache line.
struct HotRecord {
  // Zero marks an empty record; real anchors are odd.
  std::uint64_t anchor = 0;
  std::uint32_t suffix_check = 0;
  std::uint16_t last_used_epoch = 0;
  // kWideMarker when the bytes live in a wide record (whose number is in `counts`).
  std::uint8_t used = 0;
  // Changed since it was loaded from the cold store, so a spill must write it.
  std::uint8_t dirty = 0;
  std::uint8_t symbols[kNarrowSymbols] = {};
  std::uint16_t counts[kNarrowSymbols] = {};
};
static_assert(sizeof(HotRecord) == 64, "a hot record is one cache line");

struct WideRecord {
  std::uint32_t used = 0;
  std::uint8_t symbols[kWideSymbols] = {};
  std::uint16_t counts[kWideSymbols] = {};
};

// A context as the cold store keeps it, at any width.
struct StoredRecord {
  std::uint64_t anchor = 0;
  std::uint32_t suffix_check = 0;
  std::uint8_t used = 0;
  std::uint8_t symbols[kWideSymbols] = {};
  std::uint16_t counts[kWideSymbols] = {};
};

inline std::uint32_t total_count(const StoredRecord& record) {
  std::uint32_t total = 0;
  for (std::uint32_t index = 0; index < record.used; ++index) {
    total += record.counts[index];
  }
  return total;
}

class HotTable {
 public:
  HotTable(std::size_t table_bytes, std::size_t wide_bytes)
      : bucket_count_(table_bytes / (sizeof(HotRecord) + sizeof(std::uint16_t)) / kRecordsPerBucket),
        tags_(bucket_count_ * kRecordsPerBucket, 0),
        records_(bucket_count_ * kRecordsPerBucket),
        wide_records_(wide_bytes / sizeof(WideRecord)) {
    free_wide_records_.reserve(wide_records_.size());
    for (std::size_t index = wide_records_.size(); index-- > 0;) {
      free_wide_records_.push_back(static_cast<std::uint32_t>(index));
    }
  }

  void prefetch(std::uint64_t anchor, std::uint32_t suffix_check) const {
    const Place place = place_of(anchor, suffix_check);
    __builtin_prefetch(&tags_[place.first_bucket * kRecordsPerBucket]);
    __builtin_prefetch(&tags_[place.second_bucket * kRecordsPerBucket]);
  }

  HotRecord* find(std::uint64_t anchor, std::uint32_t suffix_check) {
    const std::size_t position = position_of(anchor, suffix_check);
    if (position == kAbsent) {
      return nullptr;
    }
    return &records_[position];
  }

  bool contains(std::uint64_t anchor, std::uint32_t suffix_check) const {
    return position_of(anchor, suffix_check) != kAbsent;
  }

  // Returns nullptr when both buckets are full; the next spill makes room.
  HotRecord* find_or_create(std::uint64_t anchor, std::uint32_t suffix_check) {
    HotRecord* existing = find(anchor, suffix_check);
    if (existing != nullptr) {
      return existing;
    }
    HotRecord* created = claim_empty_record(anchor, suffix_check);
    if (created == nullptr) {
      return nullptr;
    }
    created->dirty = 1;
    return created;
  }

  // Puts a record read from the cold store into RAM unless RAM already holds
  // that context (then RAM's copy is the newer one).
  void insert_loaded(const StoredRecord& loaded, std::uint16_t epoch) {
    if (find(loaded.anchor, loaded.suffix_check) != nullptr) {
      return;
    }
    HotRecord* record = claim_empty_record(loaded.anchor, loaded.suffix_check);
    if (record == nullptr) {
      return;
    }
    record->last_used_epoch = epoch;
    if (loaded.used > kNarrowSymbols && !free_wide_records_.empty()) {
      WideRecord& wide = wide_records_[take_wide_record(*record)];
      wide.used = loaded.used;
      std::memcpy(wide.symbols, loaded.symbols, loaded.used);
      std::memcpy(wide.counts, loaded.counts, loaded.used * sizeof(std::uint16_t));
      return;
    }
    // Without a free wide record, the first bytes stored are kept.
    const std::uint8_t kept = std::min<std::uint8_t>(loaded.used, static_cast<std::uint8_t>(kNarrowSymbols));
    record->used = kept;
    std::memcpy(record->symbols, loaded.symbols, kept);
    std::memcpy(record->counts, loaded.counts, kept * sizeof(std::uint16_t));
  }

  chunk_graph::SlotView view(const HotRecord& record) const {
    chunk_graph::SlotView view;
    if (record.used == kWideMarker) {
      const WideRecord& wide = wide_records_[wide_index_of(record)];
      view.counts = wide.counts;
      view.symbols = wide.symbols;
      view.used = wide.used;
      return view;
    }
    view.counts = record.counts;
    view.symbols = record.symbols;
    view.used = record.used;
    return view;
  }

  // Counts one more `symbol` and returns its count before. A full narrow
  // record grows into a wide one; a full wide record (or a narrow one when no
  // wide record is free) gives the rarest byte's place to the new one.
  std::uint32_t add(HotRecord& record, std::uint8_t symbol) {
    record.dirty = 1;
    if (record.used == kWideMarker) {
      WideRecord& wide = wide_records_[wide_index_of(record)];
      return add_to(wide.symbols, wide.counts, wide.used, kWideSymbols, symbol);
    }
    const bool is_full = record.used == kNarrowSymbols;
    if (is_full && !contains(record, symbol) && !free_wide_records_.empty()) {
      const HotRecord narrow = record;
      WideRecord& wide = wide_records_[take_wide_record(record)];
      wide.used = narrow.used;
      std::memcpy(wide.symbols, narrow.symbols, narrow.used);
      std::memcpy(wide.counts, narrow.counts, narrow.used * sizeof(std::uint16_t));
      return add_to(wide.symbols, wide.counts, wide.used, kWideSymbols, symbol);
    }
    std::uint32_t used = record.used;
    const std::uint32_t before = add_to(record.symbols, record.counts, used, kNarrowSymbols, symbol);
    record.used = static_cast<std::uint8_t>(used);
    return before;
  }

  StoredRecord stored_copy(std::size_t position) const {
    const HotRecord& record = records_[position];
    const chunk_graph::SlotView bytes = view(record);
    StoredRecord stored;
    stored.anchor = record.anchor;
    stored.suffix_check = record.suffix_check;
    stored.used = static_cast<std::uint8_t>(bytes.used);
    std::memcpy(stored.symbols, bytes.symbols, bytes.used);
    std::memcpy(stored.counts, bytes.counts, bytes.used * sizeof(std::uint16_t));
    return stored;
  }

  bool needs_spill(double fill_limit) const {
    return static_cast<double>(occupied_) >= fill_limit * static_cast<double>(records_.size());
  }

  // The positions of about `wanted` records, the least recently used first.
  std::vector<std::size_t> least_recently_used(std::uint16_t current_epoch, std::size_t wanted) const {
    std::vector<std::size_t> ages(kEpochValues, 0);
    for (std::size_t position = 0; position < records_.size(); ++position) {
      if (tags_[position] != 0) {
        ++ages[age_of(records_[position], current_epoch)];
      }
    }
    std::size_t oldest_age_kept = kEpochValues;
    std::size_t chosen = 0;
    while (oldest_age_kept > 0 && chosen < wanted) {
      --oldest_age_kept;
      chosen += ages[oldest_age_kept];
    }
    std::vector<std::size_t> positions;
    positions.reserve(chosen);
    for (std::size_t position = 0; position < records_.size(); ++position) {
      if (tags_[position] != 0 && age_of(records_[position], current_epoch) >= oldest_age_kept) {
        positions.push_back(position);
      }
    }
    return positions;
  }

  const HotRecord& record_at(std::size_t position) const { return records_[position]; }

  void remove(std::size_t position) {
    HotRecord& record = records_[position];
    if (record.used == kWideMarker) {
      const std::uint32_t wide_index = wide_index_of(record);
      wide_records_[wide_index] = WideRecord{};
      free_wide_records_.push_back(wide_index);
    }
    record = HotRecord{};
    tags_[position] = 0;
    --occupied_;
  }

  std::size_t memory_bytes() const {
    return records_.size() * sizeof(HotRecord) + tags_.size() * sizeof(std::uint16_t) +
           wide_records_.size() * (sizeof(WideRecord) + sizeof(std::uint32_t));
  }
  std::size_t occupied() const { return occupied_; }
  std::size_t capacity() const { return records_.size(); }
  std::size_t wide_in_use() const { return wide_records_.size() - free_wide_records_.size(); }
  std::uint64_t refused_insertions() const { return refused_insertions_; }

 private:
  static constexpr std::size_t kRecordsPerBucket = 8;
  static constexpr std::size_t kEpochValues = std::size_t{1} << 16;
  static constexpr std::uint8_t kWideMarker = 0xFF;
  static constexpr std::size_t kAbsent = ~std::size_t{0};
  // Counts are halved before they overflow 16 bits; the ratios stay.
  static constexpr std::uint32_t kCountLimit = 65000;

  // A context may sit in either of two buckets (the emptier one is taken),
  // which keeps buckets from overflowing until the table is nearly full.
  // A 16-bit tag per record lets a lookup skip records without touching them.
  struct Place {
    std::size_t first_bucket;
    std::size_t second_bucket;
    std::uint16_t tag;
  };

  Place place_of(std::uint64_t anchor, std::uint32_t suffix_check) const {
    const std::uint64_t hash = chunk_graph::combine_hash(anchor, suffix_check);
    const std::uint64_t second_hash = chunk_graph::mix_hash(hash);
    Place place;
    place.first_bucket = static_cast<std::size_t>(hash % bucket_count_);
    place.second_bucket = static_cast<std::size_t>(second_hash % bucket_count_);
    // Zero marks an empty record.
    place.tag = static_cast<std::uint16_t>((hash >> 48) | 1u);
    return place;
  }

  std::size_t position_of(std::uint64_t anchor, std::uint32_t suffix_check) const {
    const Place place = place_of(anchor, suffix_check);
    const std::size_t found = position_in_bucket(place.first_bucket, place.tag, anchor, suffix_check);
    if (found != kAbsent) {
      return found;
    }
    return position_in_bucket(place.second_bucket, place.tag, anchor, suffix_check);
  }

  std::size_t position_in_bucket(std::size_t bucket, std::uint16_t tag, std::uint64_t anchor,
                                 std::uint32_t suffix_check) const {
    const std::size_t first = bucket * kRecordsPerBucket;
    for (std::size_t position = first; position < first + kRecordsPerBucket; ++position) {
      if (tags_[position] != tag) {
        continue;
      }
      const HotRecord& record = records_[position];
      if (record.anchor == anchor && record.suffix_check == suffix_check) {
        return position;
      }
    }
    return kAbsent;
  }

  HotRecord* claim_empty_record(std::uint64_t anchor, std::uint32_t suffix_check) {
    const Place place = place_of(anchor, suffix_check);
    std::size_t bucket = place.first_bucket;
    if (bucket_fill(place.second_bucket) < bucket_fill(place.first_bucket)) {
      bucket = place.second_bucket;
    }
    const std::size_t first = bucket * kRecordsPerBucket;
    for (std::size_t position = first; position < first + kRecordsPerBucket; ++position) {
      if (tags_[position] != 0) {
        continue;
      }
      tags_[position] = place.tag;
      HotRecord& record = records_[position];
      record = HotRecord{};
      record.anchor = anchor;
      record.suffix_check = suffix_check;
      ++occupied_;
      return &record;
    }
    ++refused_insertions_;
    return nullptr;
  }

  std::size_t bucket_fill(std::size_t bucket) const {
    const std::size_t first = bucket * kRecordsPerBucket;
    std::size_t fill = 0;
    for (std::size_t position = first; position < first + kRecordsPerBucket; ++position) {
      if (tags_[position] != 0) {
        ++fill;
      }
    }
    return fill;
  }

  // Takes a free wide record for `record` and returns its number; the
  // caller fills it, and the narrow record from then on only points to it.
  std::uint32_t take_wide_record(HotRecord& record) {
    const std::uint32_t wide_index = free_wide_records_.back();
    free_wide_records_.pop_back();
    record.used = kWideMarker;
    std::memcpy(record.counts, &wide_index, sizeof(wide_index));
    return wide_index;
  }

  static std::uint32_t wide_index_of(const HotRecord& record) {
    std::uint32_t wide_index = 0;
    std::memcpy(&wide_index, record.counts, sizeof(wide_index));
    return wide_index;
  }

  static bool contains(const HotRecord& record, std::uint8_t symbol) {
    for (std::uint32_t index = 0; index < record.used; ++index) {
      if (record.symbols[index] == symbol) {
        return true;
      }
    }
    return false;
  }

  static std::uint32_t add_to(std::uint8_t* symbols, std::uint16_t* counts, std::uint32_t& used,
                              std::size_t capacity, std::uint8_t symbol) {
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
    if (used < capacity) {
      symbols[used] = symbol;
      counts[used] = 1;
      ++used;
      return 0;
    }
    const std::uint16_t* rarest = std::min_element(counts, counts + used);
    const auto rarest_index = static_cast<std::size_t>(rarest - counts);
    symbols[rarest_index] = symbol;
    counts[rarest_index] = 1;
    return 0;
  }

  static void halve_counts(std::uint16_t* counts, std::uint32_t used) {
    for (std::uint32_t index = 0; index < used; ++index) {
      counts[index] = static_cast<std::uint16_t>((counts[index] + 1u) / 2u);
    }
  }

  // Epochs wrap around; records unused for a whole wrap are spilled long before.
  static std::size_t age_of(const HotRecord& record, std::uint16_t current_epoch) {
    return static_cast<std::uint16_t>(current_epoch - record.last_used_epoch);
  }

  std::size_t bucket_count_;
  std::vector<std::uint16_t> tags_;
  std::vector<HotRecord> records_;
  std::vector<WideRecord> wide_records_;
  std::vector<std::uint32_t> free_wide_records_;
  std::size_t occupied_ = 0;
  std::uint64_t refused_insertions_ = 0;
};

}  // namespace localmind::contest::ssd_walker
