// Adaptive probability map (secondary estimation, "SSE"): refines a
// probability given a small context, by learning what actually happened
// for each stretched-probability band in that context. The input is placed
// between two of kBands bands; both learn, weighted by closeness.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "contest/designs/context_mixing/logistic.h"

namespace localmind::contest::context_mixing {

constexpr std::size_t kProbabilityMapBands = 33;
constexpr float kProbabilityMapRange = 8.0F;

struct ProbabilityMapSlot {
  std::size_t lower_index = 0;
  float upper_weight = 0.0F;
};

class ProbabilityMap {
 public:
  ProbabilityMap(std::size_t context_count, const Logistic& logistic) : values_(context_count * kProbabilityMapBands) {
    for (std::size_t context = 0; context < context_count; ++context) {
      for (std::size_t band = 0; band < kProbabilityMapBands; ++band) {
        values_[context * kProbabilityMapBands + band] = logistic.squash(band_center(band));
      }
    }
  }

  float refine(float stretched, std::size_t context, ProbabilityMapSlot& slot) const {
    const float clamped = std::clamp(stretched, -kProbabilityMapRange, kProbabilityMapRange - 1e-3F);
    const float position = (clamped + kProbabilityMapRange) / band_width();
    const auto band = static_cast<std::size_t>(position);
    slot.lower_index = context * kProbabilityMapBands + band;
    slot.upper_weight = position - static_cast<float>(band);
    const float lower = values_[slot.lower_index];
    const float upper = values_[slot.lower_index + 1];
    return lower + slot.upper_weight * (upper - lower);
  }

  void update(const ProbabilityMapSlot& slot, int bit, float rate) {
    const float target = bit != 0 ? 1.0F : 0.0F;
    float& lower = values_[slot.lower_index];
    float& upper = values_[slot.lower_index + 1];
    lower += rate * (1.0F - slot.upper_weight) * (target - lower);
    upper += rate * slot.upper_weight * (target - upper);
  }

  std::size_t size_bytes() const { return values_.size() * sizeof(float); }

 private:
  static float band_width() { return 2.0F * kProbabilityMapRange / static_cast<float>(kProbabilityMapBands - 1); }
  static float band_center(std::size_t band) { return static_cast<float>(band) * band_width() - kProbabilityMapRange; }

  std::vector<float> values_;
};

}  // namespace localmind::contest::context_mixing
