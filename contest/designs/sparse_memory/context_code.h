#pragma once

// The sparse context code of the sparse_memory design, and the addresses of
// the hard locations it activates.
//
// The context code has one coordinate per (position, byte value) for the
// recent bytes, coarser case-folded coordinates for the same positions, and
// coordinates for the current and previous words. Only a few dozen of its
// millions of possible coordinates are on at any time.
//
// Hard locations follow Jaeckel's selected-coordinate design of Kanerva's
// sparse distributed memory: each address family selects a fixed set of
// coordinates, and a location of that family is activated when the context
// has exactly the values in the location's address. Finding the activated
// location of a family is then one hash of the selected values, in place of
// an overlap count over every location. Families that select fewer or
// coarser coordinates are activated by many similar contexts; families that
// select many exact coordinates are activated only by near-identical ones.

#include <array>
#include <cstddef>
#include <cstdint>

namespace localmind::contest::sparse_memory {

// The oldest byte any family can select.
constexpr std::size_t kHistoryLength = 32;
// Current word, previous word, the word before that.
constexpr std::size_t kWordsKept = 3;

// Which coordinates of the context code one address family selects.
struct FamilySpec {
  // Distance of the newest selected byte (1 = the byte just read).
  std::size_t first_distance = 1;
  // How many bytes, from first_distance back, are selected exactly.
  std::size_t exact_bytes = 0;
  // How many bytes after the exact ones are selected case-folded.
  std::size_t folded_bytes = 0;
  // How many words are selected: 1 = current word, 2 = also the previous one, ...
  std::size_t words = 0;
};

class ContextCode {
 public:
  void push(std::uint8_t byte) {
    newest_ = (newest_ + 1) % kHistoryLength;
    recent_bytes_[newest_] = byte;
    update_words(byte);
  }

  // distance 1 is the byte just read.
  std::uint8_t byte_at(std::size_t distance) const {
    return recent_bytes_[(newest_ + kHistoryLength - distance + 1) % kHistoryLength];
  }

  // The address of the location of this family that the current context
  // activates. Each family hashes differently, so families never share a
  // location even when their selected values happen to be equal.
  std::uint64_t address(const FamilySpec& family, std::size_t family_index) const {
    std::uint64_t hash = mix(kFamilySeed + family_index);
    std::size_t distance = family.first_distance;
    for (std::size_t count = 0; count < family.exact_bytes; ++count, ++distance) {
      hash = combine(hash, byte_at(distance));
    }
    for (std::size_t count = 0; count < family.folded_bytes; ++count, ++distance) {
      hash = combine(hash, fold(byte_at(distance)));
    }
    for (std::size_t word = 0; word < family.words; ++word) {
      hash = combine(hash, word_hashes_[word]);
    }
    return hash;
  }

 private:
  static constexpr std::uint64_t kFamilySeed = 0x5DEECE66DULL;
  static constexpr std::uint64_t kCombineMultiplier = 0x9E3779B97F4A7C15ULL;

  // Words are letters only, case-folded, so "The" and "the" share coordinates.
  void update_words(std::uint8_t byte) {
    const bool is_letter = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
    if (is_letter) {
      word_hashes_[0] = combine(word_hashes_[0], fold(byte));
      return;
    }
    if (word_hashes_[0] == 0) {
      return;
    }
    for (std::size_t word = kWordsKept - 1; word > 0; --word) {
      word_hashes_[word] = word_hashes_[word - 1];
    }
    word_hashes_[0] = 0;
  }

  // Case-folded coordinate: upper case shares with lower case and every
  // digit shares one value, so similar contexts share these coordinates.
  static std::uint8_t fold(std::uint8_t byte) {
    if (byte >= 'A' && byte <= 'Z') {
      return static_cast<std::uint8_t>(byte - 'A' + 'a');
    }
    if (byte >= '0' && byte <= '9') {
      return '0';
    }
    return byte;
  }

  // The splitmix64 finalizer: every input bit changes about half the output bits.
  static std::uint64_t mix(std::uint64_t value) {
    value ^= value >> 30;
    value *= 0xBF58476D1CE4E5B9ULL;
    value ^= value >> 27;
    value *= 0x94D049BB133111EBULL;
    value ^= value >> 31;
    return value;
  }

  static std::uint64_t combine(std::uint64_t hash, std::uint64_t value) {
    return mix(hash * kCombineMultiplier + value + 1);
  }

  std::array<std::uint8_t, kHistoryLength> recent_bytes_{};
  std::size_t newest_ = 0;
  std::array<std::uint64_t, kWordsKept> word_hashes_{};
};

}  // namespace localmind::contest::sparse_memory
