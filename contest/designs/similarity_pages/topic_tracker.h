// Tracks what the recent text is about, as one of a few learned topics.
//
// The recent-words vector is a fading sum of the random signatures of the
// words just read (random indexing of a bag of words), each scaled down by
// how common the word is, so "ship", "sail" and "harbour" move it more than
// "the". Online spherical k-means sorts these vectors into topics: passages
// about similar things land in the same topic, even when they share no
// exact words, so a context keyed by topic borrows the statistics of every
// passage alike.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "contest/designs/chunk_graph/hashing.h"

namespace localmind::contest::similarity_pages {

constexpr std::size_t kTopics = 64;

class TopicTracker {
 public:
  // A word ended; word_count is how often the word space has seen it.
  void read_word(std::uint64_t word, std::uint32_t word_count, bool learning) {
    const std::uint64_t signature = chunk_graph::combine_hash(kTopicSignatureSeed, word);
    const float weight = 1.0f / std::log2(2.0f + static_cast<float>(word_count));
    for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
      const bool positive = ((signature >> dimension) & 1u) != 0;
      recent_words_[dimension] *= kFade;
      recent_words_[dimension] += positive ? weight : -weight;
    }
    ++words_read_;
    if (words_read_ % kRefreshEveryWords != 0) {
      return;
    }
    refresh_topic(learning);
  }

  std::uint32_t topic() const { return topic_; }

  std::size_t memory_bytes() const { return sizeof(*this); }

 private:
  static constexpr std::size_t kDimensions = 64;  // one 64-bit hash gives a signature
  static constexpr std::uint64_t kTopicSignatureSeed = 0xcbbb9d5dc1059ed8ULL;
  // About the last 1,000 words count. Measured on 20 MB: a memory of 50
  // words gave 2.0094 bits/byte held back, 200 words 2.0085, 1,000 words
  // 2.0070.
  static constexpr float kFade = 0.999f;
  static constexpr std::uint64_t kRefreshEveryWords = 4;
  static constexpr float kCentroidMemory = 5000.0f;
  // A new topic opens only for text unlike every open one. Opening them
  // more readily (0.5, 0.8) made topics name single books: better while
  // learning, worse on held-back books, which cannot open topics.
  static constexpr float kNewCentroidSimilarity = 0.3f;

  using Vector = std::array<float, kDimensions>;

  struct Centroid {
    Vector values{};
    float norm = 0.0f;
    float members = 0.0f;
  };

  void refresh_topic(bool learning) {
    Vector normalised = recent_words_;
    float squared = 0.0f;
    for (const float value : normalised) {
      squared += value * value;
    }
    if (squared <= 0.0f) {
      return;
    }
    const float scale = 1.0f / std::sqrt(squared);
    for (float& value : normalised) {
      value *= scale;
    }
    std::size_t best = 0;
    float best_similarity = -std::numeric_limits<float>::max();
    std::size_t first_empty = kTopics;
    for (std::size_t index = 0; index < kTopics; ++index) {
      const Centroid& centroid = centroids_[index];
      if (centroid.members <= 0.0f) {
        first_empty = std::min(first_empty, index);
        continue;
      }
      float similarity = 0.0f;
      for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
        similarity += normalised[dimension] * centroid.values[dimension];
      }
      similarity /= centroid.norm;
      if (similarity > best_similarity) {
        best_similarity = similarity;
        best = index;
      }
    }
    if (learning && first_empty < kTopics && best_similarity < kNewCentroidSimilarity) {
      best = first_empty;
    }
    topic_ = static_cast<std::uint32_t>(best);
    if (!learning) {
      return;
    }
    Centroid& centroid = centroids_[best];
    centroid.members = std::min(centroid.members + 1.0f, kCentroidMemory);
    const float rate = 1.0f / centroid.members;
    float centroid_squared = 0.0f;
    for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
      centroid.values[dimension] += rate * (normalised[dimension] - centroid.values[dimension]);
      centroid_squared += centroid.values[dimension] * centroid.values[dimension];
    }
    centroid.norm = std::sqrt(centroid_squared);
  }

  Vector recent_words_{};
  std::array<Centroid, kTopics> centroids_{};
  std::uint64_t words_read_ = 0;
  std::uint32_t topic_ = 0;
};

}  // namespace localmind::contest::similarity_pages
