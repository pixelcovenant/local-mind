// Match model: finds the last place in the learned text where the recent
// bytes occurred, and predicts that the byte which followed then follows
// again. Strong on repeated names and phrases, which hashed counters only
// learn slowly.
//
// The learned text (history) and the index into it only grow while
// learning; with learning off the model reads them and only moves its
// pointer, so held-back text never becomes part of what it knows.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "contest/designs/context_mixing/bit_counter.h"
#include "contest/designs/context_mixing/logistic.h"
#include "contest/designs/context_mixing/node_tables.h"

namespace localmind::contest::context_mixing {

// A match is looked up from the last kMatchMinimumLength bytes.
constexpr std::size_t kMatchMinimumLength = 6;
// Verifying further back than this tells little more about the match.
constexpr std::size_t kMatchVerifyLength = 32;
constexpr std::size_t kMatchLengthLimit = 65535;
constexpr std::size_t kRecentBytes = 64;
// Lengths 0..15 get their own band; longer ones share bands of 8, up to 23.
constexpr std::size_t kMatchExactBands = 16;
constexpr std::size_t kMatchLengthPerLongBand = 8;
constexpr std::size_t kMatchBands = 24;

class MatchModel {
 public:
  MatchModel(int history_bits, int index_bits)
      : history_(std::size_t{1} << history_bits),
        history_mask_((std::uint64_t{1} << history_bits) - 1),
        positions_(std::size_t{1} << index_bits),
        index_mask_((std::uint64_t{1} << index_bits) - 1) {}

  // The byte the match expects next, and how sure the model is of it.
  bool has_prediction() const { return length_ > 0; }
  std::uint8_t expected_byte() const { return expected_byte_; }
  std::size_t length_band() const {
    if (length_ < kMatchExactBands) {
      return length_;
    }
    return std::min(kMatchExactBands + (length_ - kMatchExactBands) / kMatchLengthPerLongBand, kMatchBands - 1);
  }

  // Signed stretched input for every node on the expected byte's path.
  void gather(const Logistic& logistic, NodeStretches& stretches) const {
    stretches.fill(0.0F);
    if (!has_prediction()) {
      return;
    }
    const float confidence = logistic.stretch_counter(hit_counters_[length_band()].probability);
    std::size_t node = 1;
    for (int shift = kBitsPerByte - 1; shift >= 0; --shift) {
      const int expected_bit = (expected_byte_ >> shift) & 1;
      stretches[node] = expected_bit != 0 ? confidence : -confidence;
      node = node * 2 + static_cast<std::size_t>(expected_bit);
    }
  }

  // Learns how often the expected bit was right, along the path while the
  // actual byte still agreed with the expected one.
  void learn(std::uint8_t actual_byte, const CounterRates& rates) {
    if (!has_prediction()) {
      return;
    }
    BitCounter& counter = hit_counters_[length_band()];
    for (int shift = kBitsPerByte - 1; shift >= 0; --shift) {
      const int expected_bit = (expected_byte_ >> shift) & 1;
      const int actual_bit = (actual_byte >> shift) & 1;
      rates.update(counter, expected_bit == actual_bit ? 1 : 0);
      if (expected_bit != actual_bit) {
        return;
      }
    }
  }

  void advance(std::uint8_t actual_byte, bool learning) {
    follow_or_drop(actual_byte);
    if (learning) {
      history_[history_length_ & history_mask_] = actual_byte;
      ++history_length_;
    }
    recent_[recent_count_ % kRecentBytes] = actual_byte;
    ++recent_count_;
    if (recent_count_ < kMatchMinimumLength) {
      return;
    }
    const std::size_t index = static_cast<std::size_t>(recent_hash() & index_mask_);
    if (length_ == 0) {
      try_candidate(positions_[index]);
    }
    if (learning) {
      positions_[index] = history_length_;
    }
    refresh_expected_byte();
  }

  std::size_t size_bytes() const {
    return std::min<std::size_t>(history_length_, history_.size()) + positions_.size() * sizeof(std::uint64_t);
  }

 private:
  void follow_or_drop(std::uint8_t actual_byte) {
    if (length_ == 0) {
      return;
    }
    if (actual_byte != expected_byte_) {
      length_ = 0;
      return;
    }
    length_ = std::min(length_ + 1, kMatchLengthLimit);
    ++pointer_;
  }

  // The pointer is only usable while its byte is still in the history ring.
  bool readable(std::uint64_t position) const {
    return position < history_length_ && position + history_.size() > history_length_;
  }

  void refresh_expected_byte() {
    if (length_ == 0) {
      return;
    }
    if (!readable(pointer_)) {
      length_ = 0;
      return;
    }
    expected_byte_ = history_[pointer_ & history_mask_];
  }

  void try_candidate(std::uint64_t candidate) {
    if (candidate < kMatchVerifyLength || !readable(candidate)) {
      return;
    }
    if (!readable(candidate - kMatchVerifyLength)) {
      return;
    }
    const std::size_t available = std::min<std::size_t>(recent_count_, kMatchVerifyLength);
    std::size_t matched = 0;
    while (matched < available &&
           history_[(candidate - 1 - matched) & history_mask_] == recent_byte(matched)) {
      ++matched;
    }
    if (matched < kMatchMinimumLength) {
      return;
    }
    pointer_ = candidate;
    length_ = matched;
  }

  // back = 0 is the latest byte.
  std::uint8_t recent_byte(std::size_t back) const { return recent_[(recent_count_ - 1 - back) % kRecentBytes]; }

  std::uint64_t recent_hash() const {
    std::uint64_t hash = 0;
    for (std::size_t back = 0; back < kMatchMinimumLength; ++back) {
      hash = combine_hash(hash, recent_byte(back));
    }
    return hash;
  }

  std::vector<std::uint8_t> history_;
  std::uint64_t history_mask_;
  std::uint64_t history_length_ = 0;
  std::vector<std::uint64_t> positions_;
  std::uint64_t index_mask_;
  std::array<std::uint8_t, kRecentBytes> recent_{};
  std::size_t recent_count_ = 0;
  std::array<BitCounter, kMatchBands> hit_counters_{};
  std::uint64_t pointer_ = 0;
  std::size_t length_ = 0;
  std::uint8_t expected_byte_ = 0;
};

}  // namespace localmind::contest::context_mixing
