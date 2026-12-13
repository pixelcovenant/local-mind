#pragma once

// Turning the counters of the activated locations into one prediction.
//
// The next byte is predicted as 8 binary choices down a tree of 255 nodes
// (most significant bit first). At each node, every activated location gives
// how often its byte counters went each way; a learned map turns those two
// counts into a probability, and a single-layer mixer, trained only by its
// own error at that node, weighs the locations against each other. This is
// local learning: no error passes through more than one layer.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace localmind::contest::sparse_memory {

constexpr std::size_t kNodeCount = 256;  // nodes 1..255 are used; 0 is never a node
constexpr float kLogitLimit = 12.0F;

inline float logit(float probability) { return std::log(probability / (1.0F - probability)); }

inline float logistic(float value) { return 1.0F / (1.0F + std::exp(-value)); }

// The logit of a probability, by table: called thousands of times per byte.
class LogitTable {
 public:
  LogitTable() {
    for (std::size_t index = 0; index < kSteps; ++index) {
      const float probability = (static_cast<float>(index) + 0.5F) / static_cast<float>(kSteps);
      values_[index] = logit(probability);
    }
  }

  float operator()(float probability) const {
    const auto index = static_cast<std::size_t>(probability * static_cast<float>(kSteps));
    return values_[std::min(index, kSteps - 1)];
  }

 private:
  static constexpr std::size_t kSteps = 4096;
  std::array<float, kSteps> values_{};
};

// The logistic function by table, for the 255 node probabilities per byte.
class LogisticTable {
 public:
  LogisticTable() {
    for (std::size_t index = 0; index < kSteps; ++index) {
      values_[index] = logistic(static_cast<float>(index) / kStepsPerUnit - kLogitLimit);
    }
  }

  float operator()(float value) const {
    const float position = (std::clamp(value, -kLogitLimit, kLogitLimit) + kLogitLimit) * kStepsPerUnit;
    return values_[static_cast<std::size_t>(position + 0.5F)];
  }

 private:
  static constexpr float kStepsPerUnit = 256.0F;
  static constexpr std::size_t kSteps = static_cast<std::size_t>(2.0F * kLogitLimit * kStepsPerUnit) + 1;
  std::array<float, kSteps> values_{};
};

// Counts are grouped into levels: exact below 8, then four levels per
// doubling, so small counts (where each one matters) stay distinct.
constexpr std::size_t kExactCountLevels = 8;
constexpr std::size_t kLevelsPerDoubling = 4;
constexpr std::size_t kCountLevels = kExactCountLevels + 13 * kLevelsPerDoubling;

inline std::size_t count_level(std::uint32_t count) {
  if (count < kExactCountLevels) {
    return count;
  }
  const auto leading_bit = static_cast<std::size_t>(std::bit_width(count) - 1);
  const auto fraction = static_cast<std::size_t>((count >> (leading_bit - 2)) & 3U);
  const std::size_t level = kExactCountLevels + (leading_bit - 3) * kLevelsPerDoubling + fraction;
  return std::min(level, kCountLevels - 1);
}

// The smallest count that falls in a level, used for starting guesses.
inline float smallest_count_of_level(std::size_t level) {
  if (level < kExactCountLevels) {
    return static_cast<float>(level);
  }
  const std::size_t leading_bit = 3 + (level - kExactCountLevels) / kLevelsPerDoubling;
  const std::size_t fraction = (level - kExactCountLevels) % kLevelsPerDoubling;
  return static_cast<float>((kLevelsPerDoubling + fraction) << (leading_bit - 2));
}

// Learns what a pair of counts (went left n0 times, right n1 times) really
// means for one family: a location of a long context that saw one byte once
// is far more reliable than a short context that saw it once.
class CountMap {
 public:
  explicit CountMap(std::size_t context_count, std::uint32_t learning_limit)
      : entries_(context_count * kCountLevels * kCountLevels), learning_limit_(learning_limit) {
    for (std::size_t context = 0; context < context_count; ++context) {
      fill_starting_guess(context);
    }
  }

  std::size_t index(std::size_t context, std::uint32_t went_left, std::uint32_t went_right) const {
    return (context * kCountLevels + count_level(went_left)) * kCountLevels + count_level(went_right);
  }

  float probability(std::size_t entry) const { return entries_[entry].probability; }

  // Each entry averages everything it has seen until learning_limit uses,
  // then keeps following recent outcomes.
  void learn(std::size_t entry, int bit) {
    const float target = static_cast<float>(bit);
    Entry& learned = entries_[entry];
    const float rate = 1.0F / (static_cast<float>(learned.uses) + 1.5F);
    learned.probability += (target - learned.probability) * rate;
    if (learned.uses < learning_limit_) {
      ++learned.uses;
    }
  }

  std::size_t memory_bytes() const { return entries_.size() * sizeof(Entry); }

 private:
  static constexpr float kStartingPseudoCount = 0.4F;

  // Kept together so one entry is one memory read.
  struct Entry {
    float probability = 0.5F;
    std::uint32_t uses = 0;
  };

  // Before any learning, the plain ratio of the counts (with a small prior).
  void fill_starting_guess(std::size_t context) {
    for (std::size_t left_level = 0; left_level < kCountLevels; ++left_level) {
      for (std::size_t right_level = 0; right_level < kCountLevels; ++right_level) {
        const float left = smallest_count_of_level(left_level);
        const float right = smallest_count_of_level(right_level);
        const std::size_t entry = (context * kCountLevels + left_level) * kCountLevels + right_level;
        entries_[entry].probability = (right + kStartingPseudoCount) / (left + right + 2.0F * kStartingPseudoCount);
      }
    }
  }

  std::vector<Entry> entries_;
  std::uint32_t learning_limit_;
};

// One nonzero input of the mixer: most inputs are zero at most nodes (the
// location saw nothing below that node), so only the others are listed.
struct MixerInput {
  std::uint32_t index = 0;
  float value = 0.0F;
};

// A single-layer mixer in the logit domain with several weight sets; the
// caller picks the set from a small context, so the weighing can differ by
// situation (for example by how many families found a location).
class Mixer {
 public:
  Mixer(std::size_t input_count, std::size_t weight_set_count, float starting_weight)
      : input_count_(input_count), weights_(input_count * weight_set_count, starting_weight) {}

  float mix(const MixerInput* inputs, std::size_t count, std::size_t weight_set) const {
    const float* weights = &weights_[weight_set * input_count_];
    float sum = 0.0F;
    for (std::size_t input = 0; input < count; ++input) {
      sum += inputs[input].value * weights[inputs[input].index];
    }
    return std::clamp(sum, -kLogitLimit, kLogitLimit);
  }

  // One step down the gradient of the coding cost of this one bit.
  void learn(const MixerInput* inputs, std::size_t count, std::size_t weight_set, float error, float rate) {
    float* weights = &weights_[weight_set * input_count_];
    const float step = error * rate;
    for (std::size_t input = 0; input < count; ++input) {
      weights[inputs[input].index] += inputs[input].value * step;
    }
  }

  std::size_t memory_bytes() const { return weights_.size() * sizeof(float); }

 private:
  std::size_t input_count_;
  std::vector<float> weights_;
};

// A second opinion on the mixer's output: for each small context, a learned
// curve from the mixer's logit to a corrected probability, read between its
// two nearest points. It fixes systematic over- or under-confidence that a
// single weighted sum cannot.
class ProbabilityRefiner {
 public:
  // Where one refinement read its curve, kept so the same points can learn.
  struct Reading {
    std::size_t lower_entry = 0;
    float upper_share = 0.0F;
    float probability = 0.5F;
  };

  ProbabilityRefiner(std::size_t context_count, float learning_rate)
      : points_(context_count * kPoints), learning_rate_(learning_rate) {
    for (std::size_t context = 0; context < context_count; ++context) {
      for (std::size_t point = 0; point < kPoints; ++point) {
        points_[context * kPoints + point] = logistic(logit_of_point(point));
      }
    }
  }

  Reading refine(float mixer_logit, std::size_t context) const {
    const float position = (std::clamp(mixer_logit, -kLogitLimit, kLogitLimit) + kLogitLimit) / kPointSpacing;
    const auto lower = std::min(static_cast<std::size_t>(position), kPoints - 2);
    Reading reading;
    reading.lower_entry = context * kPoints + lower;
    reading.upper_share = position - static_cast<float>(lower);
    reading.probability = points_[reading.lower_entry] * (1.0F - reading.upper_share) +
                          points_[reading.lower_entry + 1] * reading.upper_share;
    return reading;
  }

  void learn(const Reading& reading, int bit) {
    const float target = static_cast<float>(bit);
    points_[reading.lower_entry] += (target - points_[reading.lower_entry]) * learning_rate_ * (1.0F - reading.upper_share);
    points_[reading.lower_entry + 1] += (target - points_[reading.lower_entry + 1]) * learning_rate_ * reading.upper_share;
  }

  std::size_t memory_bytes() const { return points_.size() * sizeof(float); }

 private:
  static constexpr std::size_t kPoints = 33;
  static constexpr float kPointSpacing = 2.0F * kLogitLimit / static_cast<float>(kPoints - 1);

  static float logit_of_point(std::size_t point) { return static_cast<float>(point) * kPointSpacing - kLogitLimit; }

  std::vector<float> points_;
  float learning_rate_;
};

}  // namespace localmind::contest::sparse_memory
