// Cuts the byte stream into words. A word is a run of letters (bytes above
// 127 count as letters, so words in UTF-8 stay whole), named by a hash of
// its lowercased bytes, so "The" and "the" are one word for the word space.
// Between words the reader keeps a hash of every byte since the last word
// ended ("the token so far"): the separator and the start of the next word.
#pragma once

#include <cstdint>

#include "contest/designs/chunk_graph/hashing.h"

namespace localmind::contest::similarity_pages {

class WordReader {
 public:
  // Reads one byte; returns true when it ended a word.
  bool read(std::uint8_t byte) {
    const bool letter = is_letter(byte);
    const bool ends_word = in_word_ && !letter;
    if (letter && !in_word_) {
      current_word_ = kWordSeed;
    }
    if (letter) {
      current_word_ = chunk_graph::combine_hash(current_word_, to_lower(byte));
    }
    if (ends_word) {
      finished_word_ = current_word_;
      token_so_far_ = kTokenSeed;
      bytes_in_token_ = 0;
    }
    in_word_ = letter;
    token_so_far_ = chunk_graph::combine_hash(token_so_far_, byte);
    ++bytes_in_token_;
    return ends_word;
  }

  std::uint64_t finished_word() const { return finished_word_; }
  std::uint64_t token_so_far() const { return token_so_far_; }
  std::uint64_t bytes_in_token() const { return bytes_in_token_; }

 private:
  static constexpr std::uint64_t kWordSeed = 0x3c6ef372fe94f82bULL;
  static constexpr std::uint64_t kTokenSeed = 0xa54ff53a5f1d36f1ULL;
  static constexpr std::uint8_t kFirstNonAsciiByte = 0x80;
  static constexpr std::uint8_t kLowercaseOffset = 'a' - 'A';

  static bool is_letter(std::uint8_t byte) {
    if (byte >= kFirstNonAsciiByte) {
      return true;
    }
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
  }

  static std::uint8_t to_lower(std::uint8_t byte) {
    if (byte >= 'A' && byte <= 'Z') {
      return static_cast<std::uint8_t>(byte + kLowercaseOffset);
    }
    return byte;
  }

  bool in_word_ = false;
  std::uint64_t current_word_ = kWordSeed;
  std::uint64_t finished_word_ = 0;
  std::uint64_t token_so_far_ = kTokenSeed;
  std::uint64_t bytes_in_token_ = 0;
};

}  // namespace localmind::contest::similarity_pages
