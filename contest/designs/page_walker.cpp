// Page walker (docs/PAGE_WALKER.md): the state is a sparse code; groups of
// its active bits name pages; the pages read vote for the next byte, the
// votes are summed, and when the result is unsure the walker takes an inner
// step through pages named by its own guesses. Learning is local: the pages
// just read gain a vote for the byte that came, and an address with no page
// gets a new one.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "contest/designs/page_walker/page_store.h"
#include "contest/designs/page_walker/sparse_state.h"
#include "contest/designs/page_walker/tuning.h"
#include "contest/designs/page_walker/vote_mixer.h"
#include "contest/designs/page_walker/working_memory.h"
#include "contest/predictor.h"

namespace localmind::contest {
namespace {

using page_walker::kContextLengthGroups;
using page_walker::kGuessesKept;
using page_walker::kInnerGroups;
using page_walker::kInnerStepConfidence;
using page_walker::kOuterGroups;
using page_walker::kPageShareOfRam;
using page_walker::kWorkingGroups;

// Every group has its own number, which keeps its pages and its weights apart.
constexpr std::size_t kFirstInnerGroup = kOuterGroups.size();
constexpr std::size_t kFirstWorkingGroup = kFirstInnerGroup + kInnerGroups.size();
constexpr std::size_t kGroupCount = kFirstWorkingGroup + kWorkingGroups.size();

template <std::size_t kCount>
using Addresses = std::array<std::uint64_t, kCount>;
template <std::size_t kCount>
using FoundPages = std::array<const page_walker::Page*, kCount>;
template <std::size_t kCount>
using CreationAllowed = std::array<bool, kCount>;

class PageWalker : public Predictor {
 public:
  explicit PageWalker(const DesignSettings& settings)
      : pages_(static_cast<std::size_t>(static_cast<double>(settings.ram_limit_bytes) * kPageShareOfRam)),
        mixer_(kGroupCount, (kContextLengthGroups + 1) * page_walker::kByteKinds) {
    address_state();
  }

  void predict(ByteProbabilities& probabilities) override {
    find_pages(outer_addresses_, outer_pages_);
    mixer_.begin_step(weight_set());
    add_votes(outer_pages_, 0);
    add_working_votes();
    mixer_.compute(probabilities);
    inner_step_taken_ = false;
    const double highest = *std::max_element(probabilities.begin(), probabilities.end());
    if (highest >= kInnerStepConfidence) {
      return;
    }
    take_inner_step(best_guesses(probabilities), probabilities);
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      learn(actual_byte);
    }
    // Working memory follows the text whether or not the design learns: it
    // is part of the state, like a network's context window.
    for (const std::uint64_t address : working_addresses_) {
      working_memory_.teach(address, actual_byte, bytes_read_);
    }
    state_.read_byte(actual_byte);
    ++bytes_read_;
    address_state();
  }

  std::size_t learned_bytes() const override { return pages_.learned_bytes(); }

 private:
  // The state moves on without writing a byte: the guesses join the state,
  // and the pages they name add their votes to the ones already summed.
  void take_inner_step(const std::array<std::uint8_t, kGuessesKept>& guesses, ByteProbabilities& probabilities) {
    state_.set_guesses(guesses);
    address_groups(kInnerGroups, kFirstInnerGroup, inner_addresses_);
    prefetch_pages(inner_addresses_);
    find_pages(inner_addresses_, inner_pages_);
    add_votes(inner_pages_, kFirstInnerGroup);
    mixer_.compute(probabilities);
    inner_step_taken_ = true;
  }

  void learn(std::uint8_t actual_byte) {
    mixer_.learn(actual_byte);
    teach_pages(outer_addresses_, outer_creation_allowed(), actual_byte);
    if (inner_step_taken_) {
      CreationAllowed<kInnerGroups.size()> always{};
      always.fill(true);
      teach_pages(inner_addresses_, always, actual_byte);
    }
  }

  void address_state() {
    address_groups(kOuterGroups, 0, outer_addresses_);
    prefetch_pages(outer_addresses_);
    address_groups(kWorkingGroups, kFirstWorkingGroup, working_addresses_);
  }

  template <std::size_t kCount>
  void address_groups(const std::array<page_walker::Group, kCount>& groups, std::size_t first_group_number,
                      Addresses<kCount>& addresses) const {
    for (std::size_t index = 0; index < kCount; ++index) {
      addresses[index] = state_.address(groups[index], first_group_number + index);
    }
  }

  template <std::size_t kCount>
  void prefetch_pages(const Addresses<kCount>& addresses) const {
    for (const std::uint64_t address : addresses) {
      pages_.prefetch(address);
    }
  }

  void add_working_votes() {
    for (std::size_t index = 0; index < kWorkingGroups.size(); ++index) {
      const page_walker::Page* page = working_memory_.find(working_addresses_[index], bytes_read_);
      if (page == nullptr) {
        continue;
      }
      mixer_.add_page(*page, kFirstWorkingGroup + index);
    }
  }

  template <std::size_t kCount>
  void find_pages(const Addresses<kCount>& addresses, FoundPages<kCount>& found) {
    for (std::size_t index = 0; index < kCount; ++index) {
      found[index] = pages_.find(addresses[index]);
    }
  }

  template <std::size_t kCount>
  void add_votes(const FoundPages<kCount>& found, std::size_t first_group_number) {
    for (std::size_t index = 0; index < kCount; ++index) {
      if (found[index] == nullptr) {
        continue;
      }
      mixer_.add_page(*found[index], first_group_number + index);
    }
  }

  // The mixer's weight set for this step: the length of the longest context
  // that has a page, and the kind of the last byte.
  std::size_t weight_set() const {
    std::size_t kind = 0;
    if (page_walker::kWeightsByByteKind) {
      kind = state_.last_byte_kind();
    }
    return longest_context_found() * page_walker::kByteKinds + kind;
  }

  std::size_t longest_context_found() const {
    if (!page_walker::kWeightsByContextLength) {
      return 0;
    }
    for (std::size_t length = kContextLengthGroups; length > 0; --length) {
      if (outer_pages_[length - 1] != nullptr) {
        return length;
      }
    }
    return 0;
  }

  // Pages are looked up again here, not reused from predict(): creating a
  // page may replace another page of the same bucket.
  template <std::size_t kCount>
  void teach_pages(const Addresses<kCount>& addresses, const CreationAllowed<kCount>& creation_allowed,
                   std::uint8_t actual_byte) {
    for (std::size_t index = 0; index < kCount; ++index) {
      page_walker::Page* page = pages_.find(addresses[index]);
      if (page == nullptr) {
        if (!creation_allowed[index]) {
          continue;
        }
        page = &pages_.create(addresses[index]);
      }
      page_walker::strengthen_vote(*page, actual_byte);
    }
  }

  // A context gets a new page only once the context one byte shorter has
  // been seen often enough: most long contexts happen once, and their pages
  // would push out useful ones. Reads the pages found in predict(), which
  // are still valid because nothing has been created since.
  CreationAllowed<kOuterGroups.size()> outer_creation_allowed() const {
    CreationAllowed<kOuterGroups.size()> allowed{};
    allowed.fill(true);
    if (page_walker::kShorterStrengthForNewPage == 0) {
      return allowed;
    }
    for (std::size_t length = 2; length <= kContextLengthGroups; ++length) {
      const page_walker::Page* shorter = outer_pages_[length - 2];
      allowed[length - 1] =
          shorter != nullptr && shorter->total_strength >= page_walker::kShorterStrengthForNewPage;
    }
    return allowed;
  }

  static std::array<std::uint8_t, kGuessesKept> best_guesses(const ByteProbabilities& probabilities) {
    std::size_t best = 0;
    std::size_t second = 1;
    if (probabilities[second] > probabilities[best]) {
      best = 1;
      second = 0;
    }
    for (std::size_t byte = 2; byte < 256; ++byte) {
      if (probabilities[byte] > probabilities[best]) {
        second = best;
        best = byte;
      } else if (probabilities[byte] > probabilities[second]) {
        second = byte;
      }
    }
    return {static_cast<std::uint8_t>(best), static_cast<std::uint8_t>(second)};
  }

  page_walker::PageStore pages_;
  page_walker::VoteMixer mixer_;
  page_walker::SparseState state_;
  page_walker::WorkingMemory working_memory_;
  Addresses<kWorkingGroups.size()> working_addresses_{};
  Addresses<kOuterGroups.size()> outer_addresses_{};
  Addresses<kInnerGroups.size()> inner_addresses_{};
  FoundPages<kOuterGroups.size()> outer_pages_{};
  FoundPages<kInnerGroups.size()> inner_pages_{};
  bool inner_step_taken_ = false;
  // Counts every byte read, learning or not, to age the working memory.
  std::uint64_t bytes_read_ = 0;
};

}  // namespace

LM_REGISTER_DESIGN(page_walker, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<PageWalker>(settings);
});

}  // namespace localmind::contest
