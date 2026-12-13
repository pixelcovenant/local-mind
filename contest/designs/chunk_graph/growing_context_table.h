// A context table whose slots grow with use. Every context starts in a
// narrow slot with room for a few different next bytes; when a context
// meets one more next byte than fits, it moves to a wide slot. Most contexts
// only ever see a few next bytes, while the frequent ones, which matter most
// for prediction, see many, so this keeps both without paying wide slots
// for every context.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "contest/designs/chunk_graph/context_table.h"

namespace localmind::contest::chunk_graph {

struct GrowingTableSpec {
  std::size_t narrow_slot_count_log2;
  std::size_t narrow_capacity;
  std::size_t wide_slot_count_log2;
  std::size_t wide_capacity;
};

class GrowingContextTable {
 public:
  // A slot handle: a narrow slot, or a wide slot with kWideFlag set.
  static constexpr std::size_t kNotFound = ContextTable::kNotFound;

  explicit GrowingContextTable(const GrowingTableSpec& spec)
      : narrow_(spec.narrow_slot_count_log2, spec.narrow_capacity),
        wide_(spec.wide_slot_count_log2, spec.wide_capacity) {
    if (spec.wide_capacity <= spec.narrow_capacity) {
      throw std::invalid_argument("growing context table: wide slots must hold more bytes than narrow ones");
    }
  }

  void prefetch(std::uint64_t hash) const {
    narrow_.prefetch(hash);
    wide_.prefetch(hash);
  }

  std::size_t find(std::uint64_t hash) const {
    const std::size_t narrow_slot = narrow_.find(hash);
    if (narrow_slot == kNotFound || !narrow_.is_moved(narrow_slot)) {
      return narrow_slot;
    }
    const std::size_t wide_slot = wide_.find(hash);
    if (wide_slot == kNotFound) {
      return kNotFound;
    }
    return wide_slot | kWideFlag;
  }

  std::size_t find_or_create(std::uint64_t hash) {
    const std::size_t narrow_slot = narrow_.find_or_create(hash);
    if (narrow_slot == kNotFound || !narrow_.is_moved(narrow_slot)) {
      return narrow_slot;
    }
    const std::size_t wide_slot = wide_.find(hash);
    if (wide_slot != kNotFound) {
      return wide_slot | kWideFlag;
    }
    // The wide table gave the context's slot to another; start it again narrow.
    narrow_.clear(narrow_slot);
    return narrow_slot;
  }

  // Counts one more `symbol` after the context and returns its count before.
  std::uint32_t add(std::size_t handle, std::uint64_t hash, std::uint8_t symbol) {
    if ((handle & kWideFlag) != 0) {
      return wide_.add(handle & ~kWideFlag, symbol);
    }
    if (!narrow_.is_full(handle) || contains(narrow_.view(handle), symbol)) {
      return narrow_.add(handle, symbol);
    }
    const std::size_t wide_slot = wide_.find_or_create(hash);
    if (wide_slot == kNotFound) {
      // No wide slot free yet: the narrow slot makes room itself.
      return narrow_.add(handle, symbol);
    }
    wide_.fill_from(wide_slot, narrow_.view(handle));
    narrow_.mark_moved(handle);
    return wide_.add(wide_slot, symbol);
  }

  SlotView view(std::size_t handle) const {
    if ((handle & kWideFlag) != 0) {
      return wide_.view(handle & ~kWideFlag);
    }
    return narrow_.view(handle);
  }

  std::size_t memory_bytes() const { return narrow_.memory_bytes() + wide_.memory_bytes(); }
  double narrow_fill() const {
    return static_cast<double>(narrow_.occupied_slots()) / static_cast<double>(narrow_.slot_count());
  }
  double wide_fill() const {
    return static_cast<double>(wide_.occupied_slots()) / static_cast<double>(wide_.slot_count());
  }

 private:
  static constexpr std::size_t kWideFlag = std::size_t{1} << 62;

  static bool contains(const SlotView& view, std::uint8_t symbol) {
    for (std::uint32_t index = 0; index < view.used; ++index) {
      if (view.symbols[index] == symbol) {
        return true;
      }
    }
    return false;
  }

  ContextTable narrow_;
  ContextTable wide_;
};

}  // namespace localmind::contest::chunk_graph
