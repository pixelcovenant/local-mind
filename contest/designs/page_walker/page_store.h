#pragma once

// Pages in RAM: a hash table of fixed-size pages. Each page holds votes for
// the next byte. A page is found by its address; when learning meets an
// address with no page, a new page takes the place of the weakest page in
// the same bucket, so memory keeps what is used and strong.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "contest/designs/page_walker/tuning.h"

namespace localmind::contest::page_walker {

struct alignas(kPageBytes) Page {
  // Part of the address, to tell this page from others in its bucket; zero
  // marks an empty place.
  std::uint32_t check = 0;
  // Sum of the strengths, which ranks pages when one must make room.
  std::uint16_t total_strength = 0;
  std::uint8_t vote_count = 0;
  std::array<std::uint8_t, kVotesPerPage> voted_bytes{};
  std::array<std::uint8_t, kVotesPerPage> strengths{};
};
static_assert(sizeof(Page) == kPageBytes, "a page must fill exactly one cache line");

class PageStore {
 public:
  explicit PageStore(std::size_t byte_budget) {
    const std::size_t bucket_budget = byte_budget / (sizeof(Page) * kPagesPerBucket);
    if (bucket_budget == 0) {
      throw std::invalid_argument("page_walker: the RAM limit leaves no room for pages");
    }
    bucket_count_ = bucket_budget;
    pages_.resize(bucket_count_ * kPagesPerBucket);
  }

  // Asks the memory system for a bucket early, so the reads of one step
  // overlap instead of waiting one after another.
  void prefetch(std::uint64_t address) const {
    const char* start = reinterpret_cast<const char*>(&pages_[first_page_of(address)]);
    for (std::size_t line = 0; line < kPagesPerBucket; ++line) {
      __builtin_prefetch(start + line * sizeof(Page));
    }
  }

  Page* find(std::uint64_t address) {
    const std::uint32_t check = check_of(address);
    const std::size_t first = first_page_of(address);
    for (std::size_t slot = 0; slot < kPagesPerBucket; ++slot) {
      if (pages_[first + slot].check == check) {
        return &pages_[first + slot];
      }
    }
    return nullptr;
  }

  // A fresh page for an address that has none: it replaces the weakest
  // page of the bucket (an empty place counts as strength zero).
  Page& create(std::uint64_t address) {
    const std::size_t first = first_page_of(address);
    std::size_t weakest = first;
    for (std::size_t slot = 1; slot < kPagesPerBucket; ++slot) {
      if (pages_[first + slot].total_strength < pages_[weakest].total_strength) {
        weakest = first + slot;
      }
    }
    if (pages_[weakest].check == 0) {
      ++pages_in_use_;
    }
    pages_[weakest] = Page{};
    pages_[weakest].check = check_of(address);
    return pages_[weakest];
  }

  std::size_t learned_bytes() const { return pages_in_use_ * sizeof(Page); }

 private:
  std::size_t first_page_of(std::uint64_t address) const {
    // Any bucket count works, so the store can fill its whole share of RAM.
    return static_cast<std::size_t>(address % bucket_count_) * kPagesPerBucket;
  }

  static std::uint32_t check_of(std::uint64_t address) {
    // Never zero, because zero marks an empty place.
    return static_cast<std::uint32_t>(address >> 32) | 1U;
  }

  std::vector<Page> pages_;
  std::size_t bucket_count_ = 0;
  std::size_t pages_in_use_ = 0;
};

inline void halve_votes(Page& page);

// Local learning on one page: the vote for the byte that came gains; when
// the page is full, the new byte takes the place of the weakest vote. When
// a vote saturates, every vote is halved, so the page keeps the proportions
// but older evidence weighs less.
inline void strengthen_vote(Page& page, std::uint8_t actual_byte) {
  for (std::size_t index = 0; index < page.vote_count; ++index) {
    if (page.voted_bytes[index] != actual_byte) {
      continue;
    }
    if (page.strengths[index] >= kMaxVoteStrength) {
      halve_votes(page);
    }
    ++page.strengths[index];
    ++page.total_strength;
    return;
  }
  if (page.vote_count < kVotesPerPage) {
    page.voted_bytes[page.vote_count] = actual_byte;
    page.strengths[page.vote_count] = 1;
    ++page.vote_count;
    ++page.total_strength;
    return;
  }
  const auto weakest = std::min_element(page.strengths.begin(), page.strengths.end());
  const auto weakest_index = static_cast<std::size_t>(weakest - page.strengths.begin());
  page.total_strength = static_cast<std::uint16_t>(page.total_strength - page.strengths[weakest_index] + 1);
  page.voted_bytes[weakest_index] = actual_byte;
  page.strengths[weakest_index] = 1;
}

inline void halve_votes(Page& page) {
  std::uint32_t total = 0;
  for (std::size_t index = 0; index < page.vote_count; ++index) {
    page.strengths[index] = static_cast<std::uint8_t>((page.strengths[index] + 1) / 2);
    total += page.strengths[index];
  }
  page.total_strength = static_cast<std::uint16_t>(total);
}

}  // namespace localmind::contest::page_walker
