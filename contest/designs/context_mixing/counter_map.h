// Secondary estimate for one model's counters: learns what a counter's
// state (how often its node was visited, and its probability) really
// means. A counter that saw its node once says 0.83, but in a long context
// the same byte follows again far more often than that; in a short one,
// less. This is the job bit-history states and their maps do in PAQ.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contest/designs/context_mixing/bit_counter.h"
#include "contest/designs/context_mixing/logistic.h"

namespace localmind::contest::context_mixing {

constexpr std::size_t kCounterMapCountBands = 14;
constexpr int kCounterMapProbabilityBits = 6;
constexpr std::size_t kCounterMapProbabilityBands = std::size_t{1} << kCounterMapProbabilityBits;
// Each cell averages its first observations, then adapts at this slowest rate.
constexpr float kCounterMapSlowestRate = 1.0F / 1024.0F;

class CounterMap {
 public:
  explicit CounterMap(const Logistic& logistic)
      : cells_(kCounterMapCountBands * kCounterMapProbabilityBands) {
    for (std::size_t count = 0; count <= kCounterCountLimit; ++count) {
      band_of_count_[count] = static_cast<std::uint8_t>(count_band(count));
    }
    for (std::size_t band = 0; band < kCounterMapCountBands; ++band) {
      for (std::size_t probability = 0; probability < kCounterMapProbabilityBands; ++probability) {
        const float centre = (static_cast<float>(probability) + 0.5F) / static_cast<float>(kCounterMapProbabilityBands);
        Cell& cell = cells_[band * kCounterMapProbabilityBands + probability];
        cell.probability = centre;
        cell.stretched = logistic.stretch(centre);
      }
    }
  }

  float stretched(const BitCounter& counter) const { return cells_[cell_index(counter)].stretched; }

  void update(const BitCounter& counter, int bit, const Logistic& logistic) {
    Cell& cell = cells_[cell_index(counter)];
    const float target = bit != 0 ? 1.0F : 0.0F;
    float rate = 1.0F / (static_cast<float>(cell.visits) + 1.5F);
    if (rate < kCounterMapSlowestRate) {
      rate = kCounterMapSlowestRate;
    } else {
      ++cell.visits;
    }
    cell.probability += rate * (target - cell.probability);
    cell.stretched = logistic.stretch(cell.probability);
  }

  std::size_t size_bytes() const { return cells_.size() * sizeof(Cell); }

 private:
  struct Cell {
    float probability = 0.5F;
    float stretched = 0.0F;
    std::uint32_t visits = 0;
  };

  static std::size_t count_band(std::size_t count) {
    // Roughly logarithmic: small counts each matter, large ones less so.
    constexpr std::array<std::uint16_t, kCounterMapCountBands - 1> kBandStarts = {1, 2, 3, 4, 5, 7, 10, 15, 23, 36, 61, 101, 161};
    std::size_t band = 0;
    while (band < kBandStarts.size() && count >= kBandStarts[band]) {
      ++band;
    }
    return band;
  }

  std::size_t cell_index(const BitCounter& counter) const {
    const std::size_t probability = counter.probability >> (kProbabilityBits - kCounterMapProbabilityBits);
    return band_of_count_[counter.count] * kCounterMapProbabilityBands + probability;
  }

  std::vector<Cell> cells_;
  std::array<std::uint8_t, kCounterCountLimit + 1> band_of_count_{};
};

}  // namespace localmind::contest::context_mixing
