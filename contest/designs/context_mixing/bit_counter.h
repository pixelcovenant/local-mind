// One adaptive bit probability: how likely the next bit is a 1 in one
// context at one node of the byte tree.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace localmind::contest::context_mixing {

constexpr std::uint16_t kCounterStartProbability = 1U << 15;
// The counter averages its first observations exactly (rate 1/(n+1.5)) and
// then keeps a fixed slowest rate, so it can still follow slow changes.
constexpr std::uint16_t kCounterCountLimit = 255;
constexpr int kRateFixedPointBits = 16;

struct BitCounter {
  std::uint16_t probability = kCounterStartProbability;
  std::uint16_t count = 0;
};

class CounterRates {
 public:
  CounterRates() {
    for (std::size_t count = 0; count <= kCounterCountLimit; ++count) {
      const double rate = 1.0 / (static_cast<double>(count) + 1.5);
      rates_[count] = static_cast<std::int32_t>(rate * static_cast<double>(1 << kRateFixedPointBits));
    }
  }

  void update(BitCounter& counter, int bit) const {
    const std::int32_t target = bit != 0 ? 65535 : 0;
    const std::int32_t current = counter.probability;
    const std::int32_t step = ((target - current) * rates_[counter.count]) / (1 << kRateFixedPointBits);
    counter.probability = static_cast<std::uint16_t>(current + step);
    if (counter.count < kCounterCountLimit) {
      ++counter.count;
    }
  }

 private:
  std::array<std::int32_t, kCounterCountLimit + 1> rates_{};
};

}  // namespace localmind::contest::context_mixing
