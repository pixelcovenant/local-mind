// Learns, while reading, which words are used alike, and sorts them into
// classes, with no gradient anywhere.
//
// Vectors (random indexing): every word has a fixed random signature of
// +1/-1 values taken from the bits of a hash of the word. A word's learned
// vector has two halves: the running sum of the signatures of the words
// that came just before it, and of the words that came just after it. Each
// added signature is scaled by 1 / log2(2 + that neighbour's count) so
// that "the" and "of" do not drown out the rarer, more telling neighbours. Words with
// similar neighbours end up with similar vectors.
//
// Classes (online spherical k-means, two levels): a word's centred, length-
// normalised vector goes to the nearest of a few coarse centroids, then to
// the nearest fine centroid inside that coarse class, and both centroids
// move a little toward it. The class is stored with the word and refreshed
// as the word keeps being seen. A coarse class is the first part of a fine
// class, as in Brown clustering, so the two granularities agree.
//
// Words seen only a few times share one "rare word" class: their vectors
// are still mostly noise.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "contest/designs/chunk_graph/hashing.h"

namespace localmind::contest::similarity_pages {

constexpr std::size_t kCoarseClasses = 32;
constexpr std::size_t kFineClassesPerCoarse = 32;
constexpr std::size_t kFineClasses = kCoarseClasses * kFineClassesPerCoarse;
// The class of rare and unknown words, at both granularities.
constexpr std::uint32_t kRareFineClass = kFineClasses;
constexpr std::uint32_t kRareCoarseClass = kCoarseClasses;

struct WordClasses {
  std::uint32_t fine = kRareFineClass;
  std::uint32_t coarse = kRareCoarseClass;
};

class WordSpace {
 public:

  explicit WordSpace(std::size_t vocabulary_log2)
      : entry_mask_((std::size_t{1} << vocabulary_log2) - 1),
        checks_(entry_mask_ + 1, 0),
        counts_(entry_mask_ + 1, 0),
        fine_classes_(entry_mask_ + 1, kRareFineClass),
        vectors_((entry_mask_ + 1) * kDimensions, 0.0f),
        coarse_centroids_(kCoarseClasses),
        fine_centroids_(kFineClasses) {}

  // `word` came right after `previous_word`: each learns from the other.
  void learn_pair(std::uint64_t previous_word, std::uint64_t word) {
    const std::size_t word_entry = find_or_create(word);
    if (counts_[word_entry] < std::numeric_limits<std::uint32_t>::max()) {
      ++counts_[word_entry];
    }
    const std::size_t previous_entry = find(previous_word);
    if (previous_entry != kNotFound) {
      add_signature(word_entry, kLeftHalf, previous_word, counts_[previous_entry]);
      add_signature(previous_entry, kRightHalf, word, counts_[word_entry]);
    }
    if (is_due_for_class(counts_[word_entry])) {
      fine_classes_[word_entry] = assign_class(word_entry);
    }
  }

  // The word's stored classes; never changes anything.
  WordClasses classes_of(std::uint64_t word) const {
    const std::size_t entry = find(word);
    WordClasses classes;
    if (entry == kNotFound || fine_classes_[entry] == kRareFineClass) {
      return classes;
    }
    classes.coarse = fine_classes_[entry] / static_cast<std::uint32_t>(kFineClassesPerCoarse);
    if (counts_[entry] >= kMinimumCountForFineClass) {
      classes.fine = fine_classes_[entry];
    }
    return classes;
  }

  // How often the word was seen (0 if unknown).
  std::uint32_t count_of(std::uint64_t word) const {
    const std::size_t entry = find(word);
    if (entry == kNotFound) {
      return 0;
    }
    return counts_[entry];
  }

  std::size_t memory_bytes() const {
    const std::size_t per_entry = sizeof(std::uint32_t) * 2 + sizeof(std::uint32_t) + kDimensions * sizeof(float);
    return (entry_mask_ + 1) * per_entry + (kCoarseClasses + kFineClasses) * sizeof(Centroid);
  }

 private:
  static constexpr std::size_t kHalfDimensions = 64;  // one 64-bit hash gives a signature
  static constexpr std::size_t kDimensions = 2 * kHalfDimensions;
  static constexpr std::size_t kLeftHalf = 0;
  static constexpr std::size_t kRightHalf = kHalfDimensions;
  static constexpr std::size_t kEntriesPerBucket = 4;
  static constexpr std::size_t kNotFound = std::numeric_limits<std::size_t>::max();
  static constexpr std::uint64_t kSignatureSeed = 0x510e527fade682d1ULL;

  // A word's vector is trusted enough for a coarse class once the word was
  // seen this often, and for a fine class later; before, the word is in the
  // rare class at that granularity. A noisy class costs more than none:
  // the rare word borrows the statistics of a frequent stranger.
  static constexpr std::uint32_t kMinimumCountForCoarseClass = 8;
  static constexpr std::uint32_t kMinimumCountForFineClass = 48;
  // Classes are refreshed at every sighting while a word is young, then
  // every kRefreshEvery sightings, when its vector has moved a little.
  static constexpr std::uint32_t kRefreshAlwaysBelow = 64;
  static constexpr std::uint32_t kRefreshEvery = 32;
  // A centroid is the mean of up to this many recent members, so it keeps
  // following words whose vectors are still settling.
  static constexpr float kCentroidMemory = 2000.0f;
  // The mean vector of all words is removed before comparing, so classes
  // split on what differs between words, not on what they all share.
  static constexpr float kMeanRate = 1e-4f;
  // An empty centroid is opened for a word that fits no open one this well.
  static constexpr float kNewCentroidSimilarity = 0.5f;

  struct Centroid {
    std::array<float, kDimensions> values{};
    float norm = 0.0f;
    float members = 0.0f;
  };

  using Vector = std::array<float, kDimensions>;

  std::size_t find(std::uint64_t word) const {
    const std::uint32_t check = check_of(word);
    const std::size_t first = first_entry_of(word);
    for (std::size_t entry = first; entry < first + kEntriesPerBucket; ++entry) {
      if (checks_[entry] == check) {
        return entry;
      }
    }
    return kNotFound;
  }

  // A new word takes the place of the least seen word in its bucket.
  std::size_t find_or_create(std::uint64_t word) {
    const std::size_t existing = find(word);
    if (existing != kNotFound) {
      return existing;
    }
    const std::size_t first = first_entry_of(word);
    std::size_t victim = first;
    for (std::size_t entry = first + 1; entry < first + kEntriesPerBucket; ++entry) {
      if (counts_[entry] < counts_[victim]) {
        victim = entry;
      }
    }
    checks_[victim] = check_of(word);
    counts_[victim] = 0;
    fine_classes_[victim] = kRareFineClass;
    std::fill_n(vectors_.begin() + static_cast<std::ptrdiff_t>(victim * kDimensions), kDimensions, 0.0f);
    return victim;
  }

  void add_signature(std::size_t entry, std::size_t half, std::uint64_t neighbour, std::uint32_t neighbour_count) {
    const std::uint64_t signature = chunk_graph::combine_hash(kSignatureSeed, neighbour);
    // Measured on 20 MB: 1 / log2(2 + count) gave 2.0099 bits/byte held back,
    // 1 / sqrt(count) 2.0126 (rare neighbours then drown out the rest).
    const float weight = 1.0f / std::log2(2.0f + static_cast<float>(neighbour_count));
    float* values = vectors_.data() + entry * kDimensions + half;
    for (std::size_t dimension = 0; dimension < kHalfDimensions; ++dimension) {
      const bool positive = ((signature >> dimension) & 1u) != 0;
      values[dimension] += positive ? weight : -weight;
    }
  }

  static bool is_due_for_class(std::uint32_t count) {
    if (count < kMinimumCountForCoarseClass) {
      return false;
    }
    return count < kRefreshAlwaysBelow || count % kRefreshEvery == 0;
  }

  std::uint32_t assign_class(std::size_t entry) {
    const Vector features = centred_features(entry);
    const std::size_t coarse = nearest_centroid(features, 0, kCoarseClasses, coarse_centroids_);
    move_centroid(coarse_centroids_[coarse], features);
    const std::size_t first_fine = coarse * kFineClassesPerCoarse;
    const std::size_t fine = nearest_centroid(features, first_fine, kFineClassesPerCoarse, fine_centroids_);
    move_centroid(fine_centroids_[fine], features);
    return static_cast<std::uint32_t>(fine);
  }

  // Each half normalised on its own (so neither side dominates), the mean
  // of all words removed, then the whole normalised.
  Vector centred_features(std::size_t entry) {
    const float* values = vectors_.data() + entry * kDimensions;
    Vector features{};
    for (const std::size_t half : {kLeftHalf, kRightHalf}) {
      float squared = 0.0f;
      for (std::size_t dimension = half; dimension < half + kHalfDimensions; ++dimension) {
        squared += values[dimension] * values[dimension];
      }
      if (squared <= 0.0f) {
        continue;
      }
      const float scale = 1.0f / std::sqrt(2.0f * squared);
      for (std::size_t dimension = half; dimension < half + kHalfDimensions; ++dimension) {
        features[dimension] = values[dimension] * scale;
      }
    }
    float squared = 0.0f;
    for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
      mean_[dimension] += kMeanRate * (features[dimension] - mean_[dimension]);
      features[dimension] -= mean_[dimension];
      squared += features[dimension] * features[dimension];
    }
    if (squared <= 0.0f) {
      return features;
    }
    const float scale = 1.0f / std::sqrt(squared);
    for (float& value : features) {
      value *= scale;
    }
    return features;
  }

  // The most similar open centroid in [first, first + count), or the first
  // empty one when none fits well.
  static std::size_t nearest_centroid(const Vector& features, std::size_t first, std::size_t count,
                                      const std::vector<Centroid>& centroids) {
    std::size_t best = first;
    float best_similarity = -std::numeric_limits<float>::max();
    std::size_t first_empty = kNotFound;
    for (std::size_t index = first; index < first + count; ++index) {
      const Centroid& centroid = centroids[index];
      if (centroid.members <= 0.0f || centroid.norm <= 0.0f) {
        first_empty = std::min(first_empty, index);
        continue;
      }
      const float similarity = dot(features, centroid.values) / centroid.norm;
      if (similarity > best_similarity) {
        best_similarity = similarity;
        best = index;
      }
    }
    if (first_empty != kNotFound && best_similarity < kNewCentroidSimilarity) {
      return first_empty;
    }
    return best;
  }

  static void move_centroid(Centroid& centroid, const Vector& features) {
    centroid.members = std::min(centroid.members + 1.0f, kCentroidMemory);
    const float rate = 1.0f / centroid.members;
    float squared = 0.0f;
    for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
      centroid.values[dimension] += rate * (features[dimension] - centroid.values[dimension]);
      squared += centroid.values[dimension] * centroid.values[dimension];
    }
    centroid.norm = std::sqrt(squared);
  }

  static float dot(const Vector& left, const Vector& right) {
    float total = 0.0f;
    for (std::size_t dimension = 0; dimension < kDimensions; ++dimension) {
      total += left[dimension] * right[dimension];
    }
    return total;
  }

  static std::uint32_t check_of(std::uint64_t word) {
    // Zero marks an empty entry, so a real check is never zero.
    return static_cast<std::uint32_t>(word >> 32) | 1u;
  }

  std::size_t first_entry_of(std::uint64_t word) const {
    return static_cast<std::size_t>(word) & entry_mask_ & ~(kEntriesPerBucket - 1);
  }

  std::size_t entry_mask_;
  std::vector<std::uint32_t> checks_;
  std::vector<std::uint32_t> counts_;
  std::vector<std::uint32_t> fine_classes_;
  std::vector<float> vectors_;
  std::vector<Centroid> coarse_centroids_;
  std::vector<Centroid> fine_centroids_;
  Vector mean_{};
};

}  // namespace localmind::contest::similarity_pages
