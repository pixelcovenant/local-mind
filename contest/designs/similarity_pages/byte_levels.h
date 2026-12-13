// Exact byte contexts: counts of the byte that followed each of the last
// 0..N bytes, smoothed level by level with interpolated Kneser-Ney. This is
// the exact-evidence base the similarity layer is measured against; it
// follows round 1's best design (chunk_graph) and reuses its tables.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "contest/designs/chunk_graph/growing_context_table.h"
#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/chunk_graph/kneser_ney.h"
#include "contest/predictor.h"

namespace localmind::contest::similarity_pages {

using chunk_graph::add_own_share;
using chunk_graph::combine_hash;
using chunk_graph::DiscountEstimator;
using chunk_graph::GrowingContextTable;
using chunk_graph::GrowingTableSpec;
using chunk_graph::LevelSummary;
using chunk_graph::raise_level;
using chunk_graph::SlotView;
using chunk_graph::summarize_level;

// The highest byte order whose context was found (0 if none above the
// cached low orders) and the total count of that context.
struct ByteLevelsFound {
  std::size_t highest_order = 0;
  double highest_order_total = 0.0;
};

class ByteLevels {
 public:
  // One table spec per order, index = number of previous bytes.
  explicit ByteLevels(const std::vector<GrowingTableSpec>& order_specs)
      : max_order_(order_specs.size() - 1),
        discounts_(order_specs.size()),
        slots_(order_specs.size(), GrowingContextTable::kNotFound),
        low_order_rows_(kLowOrderRowCount),
        low_order_row_is_current_(kLowOrderRowCount, 0) {
    if (order_specs.size() <= kFirstLookedUpOrder || order_specs.size() > kMaxSupportedOrders) {
      throw std::invalid_argument("byte levels: unsupported number of orders");
    }
    tables_.reserve(order_specs.size());
    for (const GrowingTableSpec& spec : order_specs) {
      tables_.emplace_back(spec);
    }
    locate();
  }

  std::size_t max_order() const { return max_order_; }

  // Fills `probabilities` from the byte contexts alone. Works from the top
  // order down, carrying the share each order passes on, so the only
  // 256-wide pass is the final one over the low-order blend.
  ByteLevelsFound predict(ByteProbabilities& probabilities) {
    probabilities.fill(0.0);
    ByteLevelsFound found;
    double share_from_above = 1.0;
    for (std::size_t order = max_order_; order >= kFirstLookedUpOrder; --order) {
      if (slots_[order] == GrowingContextTable::kNotFound) {
        continue;
      }
      const SlotView view = tables_[order].view(slots_[order]);
      const LevelSummary summary = summarize_level(view, discounts_[order]);
      if (found.highest_order == 0) {
        found.highest_order = order;
        found.highest_order_total = summary.total;
      }
      add_own_share(view, discounts_[order], summary, share_from_above, probabilities);
      share_from_above *= summary.lower_share;
    }
    const ByteProbabilities& low_orders = low_order_row(recent_bytes_ & (kLowOrderRowCount - 1));
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      probabilities[byte] += share_from_above * low_orders[byte];
    }
    return found;
  }

  // Kneser-Ney's lower orders count in how many different longer contexts a
  // byte followed, not how often. Updating a lower order only when the byte
  // was new at the order above gives exactly those counts.
  void learn(std::uint8_t actual_byte) {
    for (std::size_t order = max_order_ + 1; order-- > 0;) {
      GrowingContextTable& table = tables_[order];
      const std::uint64_t hash = context_hash(order);
      const std::size_t slot = table.find_or_create(hash);
      if (slot == GrowingContextTable::kNotFound) {
        continue;
      }
      const std::uint32_t count_before = table.add(slot, hash, actual_byte);
      discounts_[order].record(count_before);
      if (order < kFirstLookedUpOrder) {
        forget_low_order_rows(order);
      }
      if (count_before > 0) {
        return;
      }
    }
  }

  void refresh_discounts() {
    for (DiscountEstimator& discounts : discounts_) {
      discounts.refresh();
    }
    std::fill(low_order_row_is_current_.begin(), low_order_row_is_current_.end(), 0);
  }

  void advance(std::uint8_t actual_byte) {
    constexpr std::size_t kNewestOlderByteShift = 56;
    older_bytes_ = (older_bytes_ << kBitsPerByte) | (recent_bytes_ >> kNewestOlderByteShift);
    recent_bytes_ = (recent_bytes_ << kBitsPerByte) | actual_byte;
    locate();
  }

  std::size_t memory_bytes() const {
    std::size_t total = low_order_rows_.size() * sizeof(ByteProbabilities);
    for (const GrowingContextTable& table : tables_) {
      total += table.memory_bytes();
    }
    return total;
  }

 private:
  static constexpr std::size_t kBitsPerByte = 8;
  static constexpr std::size_t kByteValues = 256;
  // recent_bytes_ and older_bytes_ hold 16 bytes, so 16 orders at most.
  static constexpr std::size_t kMaxSupportedOrders = 17;
  // Orders 0 and 1 change rarely once learned (Kneser-Ney updates them only
  // for new longer contexts), so their blend is kept per previous byte
  // instead of being recomputed for every prediction.
  static constexpr std::size_t kFirstLookedUpOrder = 2;
  static constexpr std::size_t kLowOrderRowCount = std::size_t{1} << (kBitsPerByte * (kFirstLookedUpOrder - 1));
  static constexpr std::uint64_t kByteContextSeed = 0x6a09e667f3bcc908ULL;
  static constexpr double kUniformProbability = 1.0 / 256.0;

  // Starts every lookup before waiting for any, so their memory loads overlap.
  void locate() {
    std::array<std::uint64_t, kMaxSupportedOrders> hashes{};
    for (std::size_t order = kFirstLookedUpOrder; order <= max_order_; ++order) {
      hashes[order] = context_hash(order);
      tables_[order].prefetch(hashes[order]);
    }
    for (std::size_t order = kFirstLookedUpOrder; order <= max_order_; ++order) {
      slots_[order] = tables_[order].find(hashes[order]);
    }
  }

  // The blend of uniform and the orders below kFirstLookedUpOrder after the
  // given previous bytes, rebuilt only when learning changed one of them.
  const ByteProbabilities& low_order_row(std::uint64_t previous_bytes) {
    ByteProbabilities& row = low_order_rows_[previous_bytes];
    if (low_order_row_is_current_[previous_bytes] != 0) {
      return row;
    }
    row.fill(kUniformProbability);
    for (std::size_t order = 0; order < kFirstLookedUpOrder; ++order) {
      const std::size_t slot = tables_[order].find(hash_of(order, previous_bytes, 0));
      if (slot != GrowingContextTable::kNotFound) {
        raise_level(tables_[order].view(slot), discounts_[order], row);
      }
    }
    low_order_row_is_current_[previous_bytes] = 1;
    return row;
  }

  // A change at `changed_order` touches every row whose last changed_order
  // bytes are the current ones.
  void forget_low_order_rows(std::size_t changed_order) {
    const std::size_t shared_bits = kBitsPerByte * changed_order;
    const std::uint64_t shared_bytes = recent_bytes_ & ((std::uint64_t{1} << shared_bits) - 1);
    const std::uint64_t older_byte_patterns = kLowOrderRowCount >> shared_bits;
    for (std::uint64_t older_bytes = 0; older_bytes < older_byte_patterns; ++older_bytes) {
      low_order_row_is_current_[(older_bytes << shared_bits) | shared_bytes] = 0;
    }
  }

  std::uint64_t context_hash(std::size_t order) const { return hash_of(order, recent_bytes_, older_bytes_); }

  // recent_bytes holds the last 8 bytes (most recent lowest), older_bytes the 8 before.
  static std::uint64_t hash_of(std::size_t order, std::uint64_t recent_bytes, std::uint64_t older_bytes) {
    constexpr std::size_t kBytesPerWord = sizeof(recent_bytes);
    if (order < kBytesPerWord) {
      const std::uint64_t context = recent_bytes & ((std::uint64_t{1} << (kBitsPerByte * order)) - 1);
      return combine_hash(kByteContextSeed + order, context);
    }
    std::uint64_t older_context = older_bytes;
    if (order - kBytesPerWord < kBytesPerWord) {
      older_context &= (std::uint64_t{1} << (kBitsPerByte * (order - kBytesPerWord))) - 1;
    }
    return combine_hash(combine_hash(kByteContextSeed + order, recent_bytes), older_context);
  }

  std::size_t max_order_;
  std::vector<GrowingContextTable> tables_;
  std::vector<DiscountEstimator> discounts_;
  std::vector<std::size_t> slots_;
  std::uint64_t recent_bytes_ = 0;
  std::uint64_t older_bytes_ = 0;
  std::vector<ByteProbabilities> low_order_rows_;
  std::vector<std::uint8_t> low_order_row_is_current_;
};

}  // namespace localmind::contest::similarity_pages
