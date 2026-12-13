#pragma once

// Sums the byte votes of the pages read in one step. Each page's vote for a
// byte counts twice: as log(1 + strength / prior), which separates seen from
// unseen bytes, and as the byte's share of the page's strength, which ranks
// the seen ones. Each part has a weight chosen by the page's group and by
// how much evidence the page holds; a learned bias per byte plays the part
// of a page that always answers. The summed votes go
// through a softmax. The weights and the bias learn from their own error
// (one layer, a local rule).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contest/designs/page_walker/page_store.h"
#include "contest/designs/page_walker/tuning.h"
#include "contest/predictor.h"

namespace localmind::contest::page_walker {

class VoteMixer {
 public:
  VoteMixer(std::size_t group_count, std::size_t weight_set_count)
      : group_count_(group_count),
        log_weights_(weight_set_count * group_count * kEvidenceLevels, kInitialWeight),
        share_weights_(weight_set_count * group_count * kEvidenceLevels, kInitialShareWeight) {
    for (std::size_t strength = 0; strength <= kMaxVoteStrength; ++strength) {
      vote_values_[strength] = std::log1p(static_cast<double>(strength) / kVotePrior);
    }
    bias_.fill(0.0);
  }

  // The weight set is chosen by the caller from what the step found, so
  // the same page can be trusted differently in different situations.
  void begin_step(std::size_t weight_set) {
    weight_set_ = weight_set;
    scores_ = bias_;
    pages_read_.clear();
  }

  void add_page(const Page& page, std::size_t group_number) {
    const std::size_t group_index = weight_set_ * group_count_ + group_number;
    const std::size_t weight_index = group_index * kEvidenceLevels + evidence_level(page);
    const double log_weight = log_weights_[weight_index];
    const double share_weight = share_weights_[weight_index] / page.total_strength;
    for (std::size_t index = 0; index < page.vote_count; ++index) {
      const std::uint8_t strength = page.strengths[index];
      scores_[page.voted_bytes[index]] += log_weight * vote_values_[strength] + share_weight * strength;
    }
    pages_read_.push_back(PageRead{&page, weight_index});
  }

  // Turns the summed votes into probabilities.
  void compute(ByteProbabilities& probabilities) {
    const double highest = *std::max_element(scores_.begin(), scores_.end());
    double sum = 0.0;
    for (std::size_t byte = 0; byte < 256; ++byte) {
      softmax_[byte] = std::exp(scores_[byte] - highest);
      sum += softmax_[byte];
    }
    for (std::size_t byte = 0; byte < 256; ++byte) {
      softmax_[byte] /= sum;
      probabilities[byte] = (1.0 - kUniformShare) * softmax_[byte] + kUniformShare / 256.0;
    }
  }

  // One step of gradient descent on the log loss of the last compute(),
  // for the weights of the pages read and for the bias. Must run before
  // the pages themselves learn, since it reads their votes as they were.
  void learn(std::uint8_t actual_byte) {
    ++bytes_learned_;
    const double rate_scale = learning_rate_scale();
    const double weight_rate = kWeightLearningRate * rate_scale;
    const double bias_rate = kBiasLearningRate * rate_scale;
    for (const PageRead& read : pages_read_) {
      const Page& page = *read.page;
      double expected_log_vote = 0.0;
      double actual_log_vote = 0.0;
      double expected_share = 0.0;
      double actual_share = 0.0;
      for (std::size_t index = 0; index < page.vote_count; ++index) {
        const double log_vote = vote_values_[page.strengths[index]];
        const double share = static_cast<double>(page.strengths[index]) / page.total_strength;
        const double probability = softmax_[page.voted_bytes[index]];
        expected_log_vote += probability * log_vote;
        expected_share += probability * share;
        if (page.voted_bytes[index] == actual_byte) {
          actual_log_vote = log_vote;
          actual_share = share;
        }
      }
      log_weights_[read.weight_index] -= weight_rate * (expected_log_vote - actual_log_vote);
      share_weights_[read.weight_index] -= weight_rate * (expected_share - actual_share);
    }
    for (std::size_t byte = 0; byte < 256; ++byte) {
      const double target = byte == actual_byte ? 1.0 : 0.0;
      bias_[byte] -= bias_rate * (softmax_[byte] - target);
    }
  }

 private:
  // The learning rate falls as 1 / sqrt(bytes learned) after the first
  // kSettleBytes: the weights describe English in general, and a steady rate
  // made them follow the last book read: stopping 0.8 MB later moved the
  // held-back score by 0.024 bits/byte.
  double learning_rate_scale() const {
    if (bytes_learned_ <= kSettleBytes) {
      return 1.0;
    }
    return std::sqrt(static_cast<double>(kSettleBytes) / static_cast<double>(bytes_learned_));
  }

  // Evidence levels: total strength in powers of two (7 levels) times the
  // number of different bytes voted for (4 levels).
  static constexpr std::size_t kStrengthLevels = 7;
  static constexpr std::size_t kSpreadLevels = 4;
  static constexpr std::size_t kEvidenceLevels = kStrengthLevels * kSpreadLevels;

  static std::size_t evidence_level(const Page& page) {
    const auto strength_bits = static_cast<std::size_t>(std::bit_width(page.total_strength));
    const std::size_t strength_level = std::min(strength_bits, kStrengthLevels) - 1;
    std::size_t spread_level = 3;
    if (page.vote_count <= 1) {
      spread_level = 0;
    } else if (page.vote_count == 2) {
      spread_level = 1;
    } else if (page.vote_count <= 5) {
      spread_level = 2;
    }
    return strength_level * kSpreadLevels + spread_level;
  }

  struct PageRead {
    const Page* page;
    std::size_t weight_index;
  };

  std::size_t group_count_ = 0;
  std::size_t weight_set_ = 0;
  std::uint64_t bytes_learned_ = 0;
  std::vector<double> log_weights_;
  std::vector<double> share_weights_;
  std::array<double, 256> bias_{};
  std::array<double, 256> scores_{};
  std::array<double, 256> softmax_{};
  std::array<double, kMaxVoteStrength + 1> vote_values_{};
  std::vector<PageRead> pages_read_;
};

}  // namespace localmind::contest::page_walker
