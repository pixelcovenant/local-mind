#pragma once

// The page walker's state: a sparse code. Each active bit has a role (which
// kind of fact it states) and a 64-bit identity drawn from a space far
// larger than the number of bits ever active, so two different facts almost
// never share a bit. The byte reader builds the next state from the byte
// just read mixed with a shifted copy of the current state; guess bits are
// added by the walker's own votes during an inner step.

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "contest/designs/page_walker/tuning.h"

namespace localmind::contest::page_walker {

enum Role : std::size_t {
  // Chain k states the last k bytes; it is the chain k-1 of the previous
  // state shifted one place and mixed with the new byte.
  kChain1,
  kChain2,
  kChain3,
  kChain4,
  kChain5,
  kChain6,
  kChain7,
  // One older byte on its own, for groups that skip a position.
  kAge1,
  kAge2,
  kAge3,
  // The last kRememberedBytes bytes, for following a long repeat.
  kLongChain,
  // The last five bytes with letter case removed.
  kFoldedChain5,
  // The letters of the current word, and the two words before it.
  kWord,
  kPreviousWord,
  kSecondPreviousWord,
  // The kinds of the last four bytes (letter, digit, space, ...).
  kKindChain,
  // The walker's own best guesses for the next byte, set by an inner step.
  kGuess1,
  kGuess2,
  kRoleCount
};

constexpr std::size_t kMaxGroupSize = 3;
// Kinds of byte the state tells apart (see byte_kind()).
constexpr std::size_t kByteKinds = 8;

// A group of active bits whose combination names one page.
struct Group {
  std::array<Role, kMaxGroupSize> roles{};
  std::size_t size = 0;
};

constexpr Group make_group(std::initializer_list<Role> roles) {
  Group group;
  for (const Role role : roles) {
    group.roles[group.size] = role;
    ++group.size;
  }
  return group;
}

// Groups read on every byte. The first kContextLengthGroups state the last
// 1, 2, ... bytes in order; the longest of them that has a page tells the
// mixer how familiar the situation is.
constexpr std::size_t kContextLengthGroups = 7;
constexpr std::array kOuterGroups = {
    make_group({kChain1}),
    make_group({kChain1, kAge1}),
    make_group({kChain1, kAge1, kAge2}),
    make_group({kChain4}),
    make_group({kChain5}),
    make_group({kChain6}),
    make_group({kChain7}),
    make_group({kWord}),
    make_group({kWord, kPreviousWord}),
    make_group({kWord, kSecondPreviousWord}),
    make_group({kWord, kPreviousWord, kSecondPreviousWord}),
    make_group({kAge1, kAge2}),
    make_group({kChain1, kAge2}),
    make_group({kChain1, kAge3}),
    make_group({kKindChain, kChain1}),
    make_group({kFoldedChain5}),
};

// Groups read in working memory: long contexts that repeat within a page
// of text.
constexpr std::array kWorkingGroups = {
    make_group({kChain4}),
    make_group({kChain6}),
    make_group({kLongChain}),
    make_group({kWord, kPreviousWord}),
};

// Groups read during an inner step: the walker's guess combined with what
// it has read, so a page answers "after this, when I expected that".
constexpr std::array kInnerGroups = {
    make_group({kGuess1, kChain2}),
    make_group({kGuess1, kChain4}),
    make_group({kGuess1, kWord}),
    make_group({kGuess1, kGuess2, kChain1}),
};

inline std::uint64_t mix_bits(std::uint64_t first, std::uint64_t second) {
  // splitmix64's finaliser applied to an asymmetric combination, so (a, b)
  // and (b, a) name different bits.
  std::uint64_t value = first * 0x9E3779B97F4A7C15ULL + second + 0x632BE59BD9B4E019ULL;
  value ^= value >> 30;
  value *= 0xBF58476D1CE4E5B9ULL;
  value ^= value >> 27;
  value *= 0x94D049BB133111EBULL;
  value ^= value >> 31;
  return value;
}

class SparseState {
 public:
  SparseState() { bits_.fill(0); }

  // The byte reader: the new state is the old one shifted by one byte and
  // mixed with the byte's own bits. Guesses belong to one step only.
  void read_byte(std::uint8_t byte) {
    for (std::size_t age = kRememberedBytes - 1; age > 0; --age) {
      history_[age] = history_[age - 1];
    }
    history_[0] = byte;

    const std::uint64_t byte_bit = mix_bits(kByteSeed, byte);
    for (std::size_t length = kLongestChain; length > 1; --length) {
      chains_[length - 1] = mix_bits(chains_[length - 2], byte_bit);
    }
    chains_[0] = byte_bit;
    for (std::size_t length = 0; length < kLongestChain; ++length) {
      bits_[kChain1 + length] = mix_bits(kChainSeed + length, chains_[length]);
    }
    bits_[kAge1] = mix_bits(kAgeSeed + 1, history_[1]);
    bits_[kAge2] = mix_bits(kAgeSeed + 2, history_[2]);
    bits_[kAge3] = mix_bits(kAgeSeed + 3, history_[3]);

    std::uint64_t long_chain = kLongChainSeed;
    for (const std::uint8_t remembered : history_) {
      long_chain = mix_bits(long_chain, remembered);
    }
    bits_[kLongChain] = long_chain;

    read_folded_and_word(byte);

    kind_chain_ = ((kind_chain_ << kKindBits) | byte_kind(byte)) & kKindChainMask;
    bits_[kKindChain] = mix_bits(kKindSeed, kind_chain_);

    bits_[kGuess1] = 0;
    bits_[kGuess2] = 0;
  }

  void set_guesses(const std::array<std::uint8_t, kGuessesKept>& guessed_bytes) {
    bits_[kGuess1] = mix_bits(kGuessSeed, guessed_bytes[0]);
    bits_[kGuess2] = mix_bits(kGuessSeed + 1, guessed_bytes[1]);
  }

  // The kind (letter, space, digit, ...) of the byte read last.
  std::size_t last_byte_kind() const { return kind_chain_ & ((1U << kKindBits) - 1); }

  // The page address of one group of active bits; the group's position in
  // its list is mixed in so two lists never share pages by accident.
  std::uint64_t address(const Group& group, std::uint64_t group_number) const {
    std::uint64_t address = mix_bits(kAddressSeed, group_number);
    for (std::size_t index = 0; index < group.size; ++index) {
      address = mix_bits(address, bits_[group.roles[index]]);
    }
    return address;
  }

 private:
  static constexpr std::uint64_t kByteSeed = 0x1000;
  static constexpr std::uint64_t kChainSeed = 0x2000;
  static constexpr std::uint64_t kAgeSeed = 0x3000;
  static constexpr std::uint64_t kFoldedSeed = 0x4000;
  static constexpr std::uint64_t kWordSeed = 0x5000;
  static constexpr std::uint64_t kKindSeed = 0x6000;
  static constexpr std::uint64_t kGuessSeed = 0x7000;
  static constexpr std::uint64_t kAddressSeed = 0x8000;
  static constexpr std::uint64_t kLongChainSeed = 0x9000;
  static constexpr std::size_t kFoldedLength = 5;
  static constexpr unsigned kKindBits = 3;
  static constexpr std::uint32_t kKindChainMask = (1U << (kKindBits * 4)) - 1;

  static bool is_upper(std::uint8_t byte) { return byte >= 'A' && byte <= 'Z'; }
  static bool is_lower(std::uint8_t byte) { return byte >= 'a' && byte <= 'z'; }

  static std::uint8_t fold_case(std::uint8_t byte) {
    if (is_upper(byte)) {
      return static_cast<std::uint8_t>(byte - 'A' + 'a');
    }
    return byte;
  }

  // A few kinds that matter for the shape of English text.
  static std::uint32_t byte_kind(std::uint8_t byte) {
    if (is_lower(byte)) {
      return 0;
    }
    if (is_upper(byte)) {
      return 1;
    }
    if (byte == ' ') {
      return 2;
    }
    if (byte == '\n') {
      return 3;
    }
    if (byte >= '0' && byte <= '9') {
      return 4;
    }
    if (byte == '.' || byte == '!' || byte == '?') {
      return 5;
    }
    if (byte == ',' || byte == ';' || byte == ':' || byte == '-') {
      return 6;
    }
    return 7;
  }

  void read_folded_and_word(std::uint8_t byte) {
    const std::uint8_t folded = fold_case(byte);
    std::uint64_t folded_chain = kFoldedSeed;
    for (std::size_t age = 0; age < kFoldedLength; ++age) {
      folded_chain = mix_bits(folded_chain, fold_case(history_[age]));
    }
    bits_[kFoldedChain5] = folded_chain;

    if (is_lower(folded)) {
      word_ = mix_bits(word_, folded);
    } else if (word_ != kWordSeed) {
      second_previous_word_ = previous_word_;
      previous_word_ = word_;
      word_ = kWordSeed;
    }
    bits_[kWord] = word_;
    bits_[kPreviousWord] = previous_word_;
    bits_[kSecondPreviousWord] = second_previous_word_;
  }

  std::array<std::uint64_t, kRoleCount> bits_{};
  std::array<std::uint64_t, kLongestChain> chains_{};
  std::array<std::uint8_t, kRememberedBytes> history_{};
  std::uint64_t word_ = kWordSeed;
  std::uint64_t previous_word_ = kWordSeed;
  std::uint64_t second_previous_word_ = kWordSeed;
  std::uint32_t kind_chain_ = 0;
};

}  // namespace localmind::contest::page_walker
