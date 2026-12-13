// Interpolated Kneser-Ney smoothing for byte distributions. Each context
// level takes the distribution of the level below it and sharpens it with its
// own counts: a seen byte keeps its count minus a discount, and the
// discounted mass is spread by the lower level's distribution.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "contest/designs/chunk_graph/context_table.h"
#include "contest/predictor.h"

namespace localmind::contest::chunk_graph {

// Estimates the three modified Kneser-Ney discounts (for bytes seen once,
// twice, and three or more times) from how many counts are 1, 2, 3 and 4
// (Chen and Goodman 1998), so no discount is a hand-picked constant.
class DiscountEstimator {
 public:
  // A count went from count_before to count_before + 1.
  void record(std::uint32_t count_before) {
    if (count_before >= 1 && count_before <= kTrackedCounts) {
      --counts_of_counts_[count_before];
    }
    if (count_before + 1 <= kTrackedCounts) {
      ++counts_of_counts_[count_before + 1];
    }
  }

  void refresh() {
    const double once = static_cast<double>(std::max<std::int64_t>(counts_of_counts_[1], 1));
    const double twice = static_cast<double>(std::max<std::int64_t>(counts_of_counts_[2], 1));
    const double three_times = static_cast<double>(std::max<std::int64_t>(counts_of_counts_[3], 1));
    const double four_times = static_cast<double>(std::max<std::int64_t>(counts_of_counts_[4], 1));
    const double ratio = once / (once + 2.0 * twice);
    discounts_[0] = std::clamp(1.0 - 2.0 * ratio * twice / once, kMinimumDiscount, 1.0 - kMinimumDiscount);
    discounts_[1] = std::clamp(2.0 - 3.0 * ratio * three_times / twice, kMinimumDiscount, 2.0 - kMinimumDiscount);
    discounts_[2] = std::clamp(3.0 - 4.0 * ratio * four_times / three_times, kMinimumDiscount, 3.0 - kMinimumDiscount);
  }

  double discount_for(std::uint32_t count) const {
    if (count >= 3) {
      return discounts_[2];
    }
    return discounts_[count - 1];
  }

 private:
  static constexpr std::uint32_t kTrackedCounts = 4;
  // Keeps every level able to pass some mass down, and every seen byte some of its own.
  static constexpr double kMinimumDiscount = 0.05;

  std::array<std::int64_t, kTrackedCounts + 1> counts_of_counts_{};
  // Typical values for English before any statistics exist.
  std::array<double, 3> discounts_{0.6, 1.0, 1.3};
};

// What a level needs before its own share can be added: the total of its
// counts and the share it passes down to the level below.
struct LevelSummary {
  double total = 0.0;
  // 1 for an empty context, which passes everything down.
  double lower_share = 1.0;
};

inline LevelSummary summarize_level(const SlotView& view, const DiscountEstimator& discounts) {
  LevelSummary summary;
  double discounted = 0.0;
  for (std::uint32_t index = 0; index < view.used; ++index) {
    summary.total += view.counts[index];
    discounted += discounts.discount_for(view.counts[index]);
  }
  if (summary.total > 0.0) {
    summary.lower_share = discounted / summary.total;
  }
  return summary;
}

// Adds the level's own share, weight * (count - discount) / total, for every
// byte seen in the context.
inline void add_own_share(const SlotView& view, const DiscountEstimator& discounts, const LevelSummary& summary,
                          double weight, ByteProbabilities& probabilities) {
  if (summary.total <= 0.0) {
    return;
  }
  const double weight_per_count = weight / summary.total;
  for (std::uint32_t index = 0; index < view.used; ++index) {
    const std::uint32_t count = view.counts[index];
    probabilities[view.symbols[index]] += weight_per_count * (count - discounts.discount_for(count));
  }
}

// The level's own share for one byte (0 if the context never saw it).
inline double own_share_of(const SlotView& view, const DiscountEstimator& discounts, const LevelSummary& summary,
                           std::uint8_t symbol) {
  for (std::uint32_t index = 0; index < view.used; ++index) {
    if (view.symbols[index] != symbol) {
      continue;
    }
    const std::uint32_t count = view.counts[index];
    return (count - discounts.discount_for(count)) / summary.total;
  }
  return 0.0;
}

// Raises `probabilities` (the lower level's distribution) by one level.
inline void raise_level(const SlotView& view, const DiscountEstimator& discounts, ByteProbabilities& probabilities) {
  const LevelSummary summary = summarize_level(view, discounts);
  for (double& probability : probabilities) {
    probability *= summary.lower_share;
  }
  add_own_share(view, discounts, summary, 1.0, probabilities);
}

}  // namespace localmind::contest::chunk_graph
