// Blends several next-byte distributions with weights that follow their
// recent accuracy: after each byte every weight is multiplied by
// exp(rate * own probability of the byte / blended probability) and the
// weights are renormalised (the exponentiated-gradient rule). A separate
// weight set is kept per situation, chosen by the caller. This is a local
// rule on one layer of weights, not backpropagation.
//
// The mixer only keeps the weights; the caller blends, because it can blend
// nested distributions far more cheaply than a generic weighted sum.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace localmind::contest::chunk_graph {

class DistributionMixer {
 public:
  DistributionMixer(std::size_t input_count, std::size_t weight_set_count, double learning_rate, double minimum_weight)
      : input_count_(input_count),
        learning_rate_(learning_rate),
        minimum_weight_(minimum_weight),
        weights_(input_count * weight_set_count, 1.0 / static_cast<double>(input_count)) {}

  const double* weights(std::size_t weight_set) const { return weights_.data() + weight_set * input_count_; }

  // input_probabilities[i] is what input i gave the byte that came.
  void learn(std::size_t weight_set, const double* input_probabilities, double mixed_probability) {
    double* weights = weights_.data() + weight_set * input_count_;
    double weight_total = 0.0;
    for (std::size_t input = 0; input < input_count_; ++input) {
      weights[input] *= std::exp(learning_rate_ * input_probabilities[input] / mixed_probability);
      weight_total += weights[input];
    }
    double floored_total = 0.0;
    for (std::size_t input = 0; input < input_count_; ++input) {
      // The floor lets an input that was bad for a while come back.
      weights[input] = std::max(weights[input] / weight_total, minimum_weight_);
      floored_total += weights[input];
    }
    for (std::size_t input = 0; input < input_count_; ++input) {
      weights[input] /= floored_total;
    }
  }

  std::size_t memory_bytes() const { return weights_.size() * sizeof(double); }

 private:
  std::size_t input_count_;
  double learning_rate_;
  double minimum_weight_;
  std::vector<double> weights_;
};

}  // namespace localmind::contest::chunk_graph
