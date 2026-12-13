// A tree of word-level contexts above the byte levels. Each level is a
// context (some previous words, exact or as their learned classes, plus the
// bytes since the last word ended) that refines its parent level: it knows
// at least as much as the parent. Each level is smoothed onto its parent
// with interpolated Kneser-Ney; the root levels are smoothed onto the byte
// levels. Branches let a level back off two ways: from (word, word) to
// (class, word), and from (class, class) to (class).
//
// Every level's distribution (its own counts nested down to the byte
// levels) is one mixer input. The blend of nested inputs is computed
// without building them one by one: each level's own share appears in its
// own input and, scaled by the lower shares on the way, in every input
// below it in the tree.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "contest/designs/chunk_graph/growing_context_table.h"
#include "contest/designs/chunk_graph/kneser_ney.h"
#include "contest/predictor.h"

namespace localmind::contest::similarity_pages {

using chunk_graph::add_own_share;
using chunk_graph::DiscountEstimator;
using chunk_graph::GrowingContextTable;
using chunk_graph::GrowingTableSpec;
using chunk_graph::LevelSummary;
using chunk_graph::own_share_of;
using chunk_graph::summarize_level;

// Marks a level that sits directly on the byte levels.
constexpr int kOnByteLevels = -1;

// Which previous words a level reads: the last `exact_words` words as they
// are, then the next `class_words` older words by their class.
struct TreeLevelSpec {
  std::size_t exact_words = 0;
  std::size_t class_words = 0;
  bool coarse_classes = false;
  // Also reads the topic of the recent text.
  bool topic = false;
  int parent = kOnByteLevels;
  GrowingTableSpec table;
};

class ContextTree {
 public:
  explicit ContextTree(const std::vector<TreeLevelSpec>& specs)
      : specs_(specs),
        discounts_(specs.size()),
        levels_(specs.size()),
        has_children_(specs.size(), false),
        combined_weights_(specs.size(), 0.0) {
    tables_.reserve(specs.size());
    for (std::size_t index = 0; index < specs.size(); ++index) {
      const int parent = specs[index].parent;
      if (parent != kOnByteLevels && (parent < 0 || static_cast<std::size_t>(parent) >= index)) {
        throw std::invalid_argument("context tree: a level's parent must come before it");
      }
      if (parent != kOnByteLevels) {
        has_children_[static_cast<std::size_t>(parent)] = true;
      }
      tables_.emplace_back(specs[index].table);
    }
  }

  std::size_t level_count() const { return specs_.size(); }
  const TreeLevelSpec& spec(std::size_t level) const { return specs_[level]; }
  bool found(std::size_t level) const { return levels_[level].slot != GrowingContextTable::kNotFound; }

  // Looks up every level's context; hashes[level] names it.
  void locate(const std::vector<std::uint64_t>& hashes) {
    for (std::size_t level = 0; level < levels_.size(); ++level) {
      levels_[level].hash = hashes[level];
      tables_[level].prefetch(hashes[level]);
    }
    for (std::size_t level = 0; level < levels_.size(); ++level) {
      Level& state = levels_[level];
      state.slot = tables_[level].find(state.hash);
      state.summary = LevelSummary{};
      if (state.slot != GrowingContextTable::kNotFound) {
        state.summary = summarize_level(tables_[level].view(state.slot), discounts_[level]);
      }
    }
  }

  // probabilities = weights[0] x byte levels + sum over levels of
  // weights[level + 1] x that level's nested distribution.
  void blend(const double* weights, const ByteProbabilities& byte_level, ByteProbabilities& probabilities) {
    combine_weights(weights);
    for (std::size_t byte = 0; byte < byte_level.size(); ++byte) {
      probabilities[byte] = byte_weight_ * byte_level[byte];
    }
    for (std::size_t level = 0; level < levels_.size(); ++level) {
      const Level& state = levels_[level];
      if (state.slot == GrowingContextTable::kNotFound) {
        continue;
      }
      add_own_share(tables_[level].view(state.slot), discounts_[level], state.summary, combined_weights_[level],
                    probabilities);
    }
  }

  // What each mixer input gave the byte that came (input 0 = byte levels).
  void input_probabilities(std::uint8_t actual_byte, double byte_level_probability, double* inputs) const {
    inputs[0] = byte_level_probability;
    for (std::size_t level = 0; level < levels_.size(); ++level) {
      const Level& state = levels_[level];
      double own_share = 0.0;
      if (state.slot != GrowingContextTable::kNotFound) {
        own_share = own_share_of(tables_[level].view(state.slot), discounts_[level], state.summary, actual_byte);
      }
      const double parent_input = inputs[parent_input_index(level)];
      inputs[level + 1] = own_share + state.summary.lower_share * parent_input;
    }
  }

  // Kneser-Ney counting through the tree: a level with children counts the
  // byte only when it was new in at least one child, so its counts say in
  // how many different refinements a byte followed.
  void learn(std::uint8_t actual_byte) {
    std::vector<bool>& child_saw_new = scratch_flags_;
    child_saw_new.assign(levels_.size(), false);
    for (std::size_t level = levels_.size(); level-- > 0;) {
      if (has_children_[level] && !child_saw_new[level]) {
        continue;
      }
      const bool is_new = count_byte(level, actual_byte);
      const int parent = specs_[level].parent;
      if (is_new && parent != kOnByteLevels) {
        child_saw_new[static_cast<std::size_t>(parent)] = true;
      }
    }
  }

  void refresh_discounts() {
    for (DiscountEstimator& discounts : discounts_) {
      discounts.refresh();
    }
  }

  std::size_t memory_bytes() const {
    std::size_t total = 0;
    for (const GrowingContextTable& table : tables_) {
      total += table.memory_bytes();
    }
    return total;
  }

 private:
  struct Level {
    std::uint64_t hash = 0;
    std::size_t slot = GrowingContextTable::kNotFound;
    LevelSummary summary;
  };

  // A level's own share appears in its input with its own weight and in
  // each ancestor's input scaled by the lower shares in between. Children
  // come after their parents, so walking backwards finishes every level's
  // combined weight before it is passed to the parent.
  void combine_weights(const double* weights) {
    byte_weight_ = weights[0];
    for (std::size_t level = 0; level < levels_.size(); ++level) {
      combined_weights_[level] = weights[level + 1];
    }
    for (std::size_t level = levels_.size(); level-- > 0;) {
      const double passed_down = levels_[level].summary.lower_share * combined_weights_[level];
      const int parent = specs_[level].parent;
      if (parent == kOnByteLevels) {
        byte_weight_ += passed_down;
      } else {
        combined_weights_[static_cast<std::size_t>(parent)] += passed_down;
      }
    }
  }

  // Returns whether the byte was new in the level's context (or the
  // context could not be stored, which counts as new for the parent).
  bool count_byte(std::size_t level, std::uint8_t actual_byte) {
    GrowingContextTable& table = tables_[level];
    const std::uint64_t hash = levels_[level].hash;
    const std::size_t slot = table.find_or_create(hash);
    if (slot == GrowingContextTable::kNotFound) {
      return true;
    }
    const std::uint32_t count_before = table.add(slot, hash, actual_byte);
    discounts_[level].record(count_before);
    return count_before == 0;
  }

  std::size_t parent_input_index(std::size_t level) const {
    const int parent = specs_[level].parent;
    if (parent == kOnByteLevels) {
      return 0;
    }
    return static_cast<std::size_t>(parent) + 1;
  }

  std::vector<TreeLevelSpec> specs_;
  std::vector<GrowingContextTable> tables_;
  std::vector<DiscountEstimator> discounts_;
  std::vector<Level> levels_;
  std::vector<bool> has_children_;
  std::vector<double> combined_weights_;
  double byte_weight_ = 0.0;
  std::vector<bool> scratch_flags_;
};

}  // namespace localmind::contest::similarity_pages
