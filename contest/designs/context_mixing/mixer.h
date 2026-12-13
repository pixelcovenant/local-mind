// Single-layer logistic mixer: adds up the models' stretched predictions
// with weights, and learns the weights online from its own error (a local
// rule: each weight moves by error times its own input, no layers behind it).
// A small context selects which weight set is used.
#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace localmind::contest::context_mixing {

// The input count must be a multiple of this (pad with zero inputs).
constexpr std::size_t kMixerLanes = 8;

class Mixer {
 public:
  Mixer(std::size_t input_count, std::size_t selector_count, float initial_weight)
      : input_count_(input_count), weights_(input_count * selector_count, initial_weight) {
    if (input_count % kMixerLanes != 0) {
      throw std::invalid_argument("mixer input count must be a multiple of kMixerLanes");
    }
  }

  // Separate partial sums let the compiler use vector instructions; one
  // running sum would make every addition wait for the previous one.
  float dot(const float* inputs, std::size_t selector) const {
    const float* weights = &weights_[selector * input_count_];
    std::array<float, kMixerLanes> partial_sums{};
    for (std::size_t start = 0; start < input_count_; start += kMixerLanes) {
      for (std::size_t lane = 0; lane < kMixerLanes; ++lane) {
        partial_sums[lane] += inputs[start + lane] * weights[start + lane];
      }
    }
    float sum = 0.0F;
    for (const float partial_sum : partial_sums) {
      sum += partial_sum;
    }
    return sum;
  }

  // error is (actual bit - predicted probability).
  void update(const float* inputs, std::size_t selector, float error, float learning_rate) {
    float* weights = &weights_[selector * input_count_];
    const float step = error * learning_rate;
    for (std::size_t index = 0; index < input_count_; ++index) {
      weights[index] += step * inputs[index];
    }
  }

  std::size_t size_bytes() const { return weights_.size() * sizeof(float); }

 private:
  std::size_t input_count_;
  std::vector<float> weights_;
};

}  // namespace localmind::contest::context_mixing
