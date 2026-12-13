// Conversions between probabilities and the logistic ("stretched") domain,
// where the mixer adds up evidence. Table based, because predict() needs
// thousands of them per byte and std::log / std::exp would dominate.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace localmind::contest::context_mixing {

// Counters keep 16-bit probabilities; stretch looks them up at 12 bits.
constexpr int kProbabilityBits = 16;
constexpr int kStretchTableBits = 12;
constexpr std::size_t kStretchTableSize = std::size_t{1} << kStretchTableBits;
// Squash covers stretch values in [-kSquashLimit, kSquashLimit]; beyond that
// a bit probability is closer to 0 or 1 than the final clamp allows anyway.
constexpr float kSquashLimit = 12.0F;
constexpr float kSquashStepsPerUnit = 128.0F;
constexpr std::size_t kSquashTableSize = static_cast<std::size_t>(2.0F * kSquashLimit * kSquashStepsPerUnit) + 2;

class Logistic {
 public:
  Logistic() {
    for (std::size_t index = 0; index < kStretchTableSize; ++index) {
      // Centre of the 12-bit cell, so neither end becomes 0 or 1.
      const double probability = (static_cast<double>(index) + 0.5) / static_cast<double>(kStretchTableSize);
      stretch_table_[index] = static_cast<float>(std::log(probability / (1.0 - probability)));
    }
    for (std::size_t index = 0; index < kSquashTableSize; ++index) {
      const double stretched = static_cast<double>(index) / kSquashStepsPerUnit - kSquashLimit;
      squash_table_[index] = static_cast<float>(1.0 / (1.0 + std::exp(-stretched)));
    }
  }

  float stretch_counter(std::uint16_t probability) const {
    return stretch_table_[probability >> (kProbabilityBits - kStretchTableBits)];
  }

  float stretch(float probability) const {
    const float clamped = std::clamp(probability, 0.0F, 1.0F);
    const auto index = static_cast<std::size_t>(clamped * static_cast<float>(kStretchTableSize - 1));
    return stretch_table_[index];
  }

  // Linear interpolation between table cells keeps the mixer's output smooth.
  float squash(float stretched) const {
    const float clamped = std::clamp(stretched, -kSquashLimit, kSquashLimit);
    const float position = (clamped + kSquashLimit) * kSquashStepsPerUnit;
    const auto lower = static_cast<std::size_t>(position);
    const float fraction = position - static_cast<float>(lower);
    return squash_table_[lower] + fraction * (squash_table_[lower + 1] - squash_table_[lower]);
  }

 private:
  std::array<float, kStretchTableSize> stretch_table_{};
  std::array<float, kSquashTableSize> squash_table_{};
};

}  // namespace localmind::contest::context_mixing
