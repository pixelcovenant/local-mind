// Design "similarity_pages": exact contexts plus contexts that generalise to
// look-alikes, learned online with no gradient.
//
// Round 1 showed that every design only knew contexts it had literally
// seen. Here a context may also borrow the statistics of contexts that are
// merely similar:
// 1. Byte level (exact): counts after the last 0..10 bytes, smoothed with
//    interpolated Kneser-Ney (as in chunk_graph).
// 2. Word space (similarity): every word gets a learned vector, the sum of
//    the random signatures of its neighbours (random indexing), and online
//    k-means sorts the vectors into 32 coarse and 1,024 fine classes. Words
//    used alike ("cat", "dog") share a class.
// 3. Topic: a fading bag of the last ~1,000 words (random signatures again),
//    sorted by online k-means into 64 topics, so passages about similar
//    things share statistics even with no words in common.
// 4. Word-context tree: next-byte counts after (previous words, the bytes
//    since the last word ended). Some levels name previous words exactly,
//    some by class or topic, so "the dog sat" can use what followed "the
//    cat". Each level refines its parent and is smoothed onto it.
// 5. Two single-layer mixers blend the byte level and every tree level,
//    each with weights learned from its own recent accuracy per situation
//    (one by how deep the byte, exact-word and class contexts were found,
//    one by the previous word's coarse class and the position in the
//    token); their blends are averaged. They learn when the similarity
//    evidence beats the exact evidence.
//
// The design "similarity_pages_exact_only" is the same without the word
// space, the topics and the class and topic levels: the ablation that
// measures what generalising adds.
//
// Learning is counting, vector sums and centroid moves; with learning off
// nothing changes except the reading position.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "contest/designs/chunk_graph/distribution_mixer.h"
#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/chunk_graph/table_fitting.h"
#include "contest/designs/similarity_pages/byte_levels.h"
#include "contest/designs/similarity_pages/context_tree.h"
#include "contest/designs/similarity_pages/topic_tracker.h"
#include "contest/designs/similarity_pages/word_reader.h"
#include "contest/designs/similarity_pages/word_space.h"
#include "contest/predictor.h"

namespace localmind::contest::similarity_pages {
namespace {

using chunk_graph::DistributionMixer;

// One table per byte order (index = number of previous bytes): narrow
// slots for every context, wide slots for contexts that meet many
// different next bytes. Sized with the tree and the word space to stay
// inside the 2 GB limit.
const std::vector<GrowingTableSpec> kByteOrderTables{
    {1, 128, 1, 256},    // order 0
    {14, 128, 10, 256},  // order 1
    {17, 128, 12, 256},  // order 2
    {19, 16, 15, 128},   // order 3
    {21, 12, 17, 96},    // order 4
    {22, 8, 18, 64},     // order 5
    {22, 6, 18, 48},     // order 6
    {22, 6, 18, 32},     // order 7
    {22, 6, 18, 32},     // order 8
    {20, 6, 16, 32},     // order 9
    {20, 6, 16, 32},     // order 10
};

// The word-context tree. Each level reads {exact previous words, then
// older words by class, coarse classes, topic, parent level, table}.
// wN is the Nth previous word, cN its fine class, CN its coarse class.
// The main branch backs off one word at a time from exact to class:
//   (C1) <- (c1) <- (w1) <- (c2 w1) <- (w2 w1) <- (c3 w2 w1) <- (w3 w2 w1)
// the class branch generalises over the whole history:
//   (C1) <- (C2 C1) <- (c2 c1) <- (c3 c2 c1), and (C2 C1) <- (C3 C2 C1)
// and the topic levels condition on what the text is about:
//   (topic), and (w1) <- (topic w1).
// Class and topic tables are smaller: there are few classes and topics.
const std::vector<TreeLevelSpec> kSimilarityTree{
    {0, 1, true, false, kOnByteLevels, {18, 32, 15, 128}},  // 0: C1
    {0, 1, false, false, 0, {19, 12, 16, 64}},              // 1: c1
    {1, 0, false, false, 1, {21, 8, 18, 64}},               // 2: w1
    {1, 1, false, false, 2, {21, 8, 17, 64}},               // 3: c2 w1
    {2, 0, false, false, 3, {22, 6, 18, 32}},               // 4: w2 w1
    {2, 1, false, false, 4, {21, 6, 17, 32}},               // 5: c3 w2 w1
    {3, 0, false, false, 5, {21, 6, 17, 32}},               // 6: w3 w2 w1
    {0, 2, true, false, 0, {19, 12, 16, 64}},               // 7: C2 C1
    {0, 2, false, false, 7, {21, 8, 17, 64}},               // 8: c2 c1
    {0, 3, true, false, 7, {20, 8, 17, 64}},                // 9: C3 C2 C1
    {0, 3, false, false, 8, {21, 6, 17, 32}},               // 10: c3 c2 c1
    {0, 0, false, true, kOnByteLevels, {19, 12, 16, 64}},   // 11: topic
    {1, 0, false, true, 2, {20, 8, 17, 64}},                // 12: topic w1
};

// The ablation: the exact word levels alone.
const std::vector<TreeLevelSpec> kExactOnlyTree{
    {1, 0, false, false, kOnByteLevels, {21, 8, 18, 64}},  // w1
    {2, 0, false, false, 0, {22, 6, 18, 32}},              // w2 w1
    {3, 0, false, false, 1, {21, 6, 17, 32}},              // w3 w2 w1
};

// Part of the RAM limit the byte order and tree tables may take. The sizes
// above take about 0.85 of the 2 GB limit, so with the full limit they are
// kept; with less (as a member of the combined design) the largest are halved.
constexpr double kTableShareOfRamLimit = 0.86;

constexpr std::size_t kWordHistory = 3;
// 2^18 words with vectors: far more than the words seen often enough to
// get a class.
constexpr std::size_t kVocabularyLog2 = 18;

// Discounts are re-estimated this often (in learned bytes); they move slowly.
constexpr std::uint64_t kDiscountRefreshBytes = 1 << 16;

// Measured flat between 0.005 and 0.06 in chunk_graph.
constexpr double kMixerLearningRate = 0.02;
constexpr double kMixerMinimumWeight = 1e-4;
// How much the highest byte context found has seen (total count below
// each limit) tells the mixer how far to trust it.
constexpr std::array<double, 3> kConfidenceLimits{2.0, 4.0, 16.0};
constexpr std::size_t kConfidenceClasses = kConfidenceLimits.size() + 1;
// Depth of the deepest exact word level found and of the deepest class level found.
constexpr std::size_t kDepthClasses = kWordHistory + 1;
// The second mixer picks its weights by the previous word's coarse class
// and how far into the token the prediction is (lengths from the last
// bucket up share one), so it learns which levels to trust where in a word.
constexpr std::size_t kTokenLengthBuckets = 4;
constexpr std::size_t kCoarseClassesWithRare = kCoarseClasses + 1;

constexpr std::uint64_t kTreeContextSeed = 0x9b05688c2b3e6c1fULL;
// Keeps class numbers apart from word hashes in context hashes.
constexpr std::uint64_t kClassSeed = 0x1f83d9abfb41bd6bULL;
constexpr std::uint64_t kTopicSeed = 0x5be0cd19137e2179ULL;

// Table sizes after fitting them into the design's share of the RAM limit.
struct FittedTables {
  std::vector<GrowingTableSpec> byte_orders;
  std::vector<TreeLevelSpec> tree_levels;
};

FittedTables fit_tables(std::size_t ram_limit_bytes, const std::vector<TreeLevelSpec>& tree_levels) {
  std::vector<GrowingTableSpec> specs = kByteOrderTables;
  for (const TreeLevelSpec& level : tree_levels) {
    specs.push_back(level.table);
  }
  const auto table_budget = static_cast<std::size_t>(static_cast<double>(ram_limit_bytes) * kTableShareOfRamLimit);
  const std::vector<GrowingTableSpec> fitted = chunk_graph::fit_tables_to_budget(specs, table_budget);
  FittedTables result;
  result.byte_orders.assign(fitted.begin(), fitted.begin() + static_cast<std::ptrdiff_t>(kByteOrderTables.size()));
  result.tree_levels = tree_levels;
  for (std::size_t level = 0; level < tree_levels.size(); ++level) {
    result.tree_levels[level].table = fitted[kByteOrderTables.size() + level];
  }
  return result;
}

class SimilarityPages : public Predictor {
 public:
  SimilarityPages(const DesignSettings& settings, const std::vector<TreeLevelSpec>& tree_levels)
      : SimilarityPages(fit_tables(settings.ram_limit_bytes, tree_levels)) {}

 private:
  // Delegated to, so the fitted sizes are worked out once before any table is made.
  explicit SimilarityPages(const FittedTables& tables)
      : byte_levels_(tables.byte_orders),
        tree_(tables.tree_levels),
        uses_classes_(tree_uses_classes(tables.tree_levels)),
        situation_mixer_(1 + tables.tree_levels.size(), situation_weight_set_count(), kMixerLearningRate,
                         kMixerMinimumWeight),
        word_mixer_(1 + tables.tree_levels.size(), word_weight_set_count(), kMixerLearningRate, kMixerMinimumWeight),
        mixer_inputs_(1 + tables.tree_levels.size(), 0.0),
        tree_hashes_(tables.tree_levels.size(), 0) {
    if (uses_classes_) {
      word_space_ = std::make_unique<WordSpace>(kVocabularyLog2);
    }
    locate_word_contexts();
  }

 public:
  // Two mixers with weights chosen by different situations; their blends
  // are averaged, which is steadier than either alone.
  void predict(ByteProbabilities& probabilities) override {
    const ByteLevelsFound found = byte_levels_.predict(byte_level_);
    const std::size_t exact_depth = exact_word_depth();
    situation_weight_set_ = choose_situation_weight_set(found, exact_depth);
    word_weight_set_ = choose_word_weight_set(exact_depth);
    tree_.blend(situation_mixer_.weights(situation_weight_set_), byte_level_, situation_blend_);
    tree_.blend(word_mixer_.weights(word_weight_set_), byte_level_, word_blend_);
    for (std::size_t byte = 0; byte < probabilities.size(); ++byte) {
      probabilities[byte] = 0.5 * (situation_blend_[byte] + word_blend_[byte]);
    }
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      learn_mixers(actual_byte);
      byte_levels_.learn(actual_byte);
      tree_.learn(actual_byte);
      refresh_discounts_now_and_then();
    }
    byte_levels_.advance(actual_byte);
    if (word_reader_.read(actual_byte)) {
      finish_word(learning);
    }
    locate_word_contexts();
  }

  std::size_t learned_bytes() const override {
    std::size_t total = byte_levels_.memory_bytes() + tree_.memory_bytes() + situation_mixer_.memory_bytes() +
                        word_mixer_.memory_bytes();
    if (uses_classes_) {
      total += word_space_->memory_bytes();
    }
    return total;
  }

 private:
  void learn_mixers(std::uint8_t actual_byte) {
    tree_.input_probabilities(actual_byte, byte_level_[actual_byte], mixer_inputs_.data());
    situation_mixer_.learn(situation_weight_set_, mixer_inputs_.data(), situation_blend_[actual_byte]);
    word_mixer_.learn(word_weight_set_, mixer_inputs_.data(), word_blend_[actual_byte]);
  }

  void refresh_discounts_now_and_then() {
    ++learned_byte_count_;
    if (learned_byte_count_ % kDiscountRefreshBytes != 0) {
      return;
    }
    byte_levels_.refresh_discounts();
    tree_.refresh_discounts();
  }

  // A word ended: the word space learns the pair, the history moves on,
  // and every class in the history is read again (learning may have moved
  // the older words to new classes).
  void finish_word(bool learning) {
    const std::uint64_t word = word_reader_.finished_word();
    if (uses_classes_ && learning && words_seen_ > 0) {
      word_space_->learn_pair(recent_words_[0], word);
    }
    ++words_seen_;
    for (std::size_t index = kWordHistory - 1; index > 0; --index) {
      recent_words_[index] = recent_words_[index - 1];
    }
    recent_words_[0] = word;
    if (!uses_classes_) {
      return;
    }
    topic_tracker_.read_word(word, word_space_->count_of(word), learning);
    for (std::size_t index = 0; index < kWordHistory; ++index) {
      recent_classes_[index] = word_space_->classes_of(recent_words_[index]);
    }
  }

  void locate_word_contexts() {
    const std::uint64_t token_so_far = word_reader_.token_so_far();
    for (std::size_t level = 0; level < tree_.level_count(); ++level) {
      tree_hashes_[level] = tree_context_hash(level, token_so_far);
    }
    tree_.locate(tree_hashes_);
  }

  // The level's previous words (exact, then by class) and the token so far.
  std::uint64_t tree_context_hash(std::size_t level, std::uint64_t token_so_far) const {
    const TreeLevelSpec& spec = tree_.spec(level);
    std::uint64_t hash = chunk_graph::combine_hash(kTreeContextSeed + level, token_so_far);
    for (std::size_t index = 0; index < spec.exact_words; ++index) {
      hash = chunk_graph::combine_hash(hash, recent_words_[index]);
    }
    if (spec.topic) {
      hash = chunk_graph::combine_hash(hash, kTopicSeed + topic_tracker_.topic());
    }
    for (std::size_t index = spec.exact_words; index < spec.exact_words + spec.class_words; ++index) {
      const WordClasses& classes = recent_classes_[index];
      const std::uint32_t word_class = spec.coarse_classes ? classes.coarse : classes.fine;
      hash = chunk_graph::combine_hash(hash, kClassSeed + word_class);
    }
    return hash;
  }

  std::size_t choose_situation_weight_set(const ByteLevelsFound& found, std::size_t exact_depth) const {
    std::size_t confidence = 0;
    while (confidence < kConfidenceLimits.size() && found.highest_order_total >= kConfidenceLimits[confidence]) {
      ++confidence;
    }
    const std::size_t byte_situation = found.highest_order * kConfidenceClasses + confidence;
    return (byte_situation * kDepthClasses + exact_depth) * kDepthClasses + class_word_depth();
  }

  std::size_t choose_word_weight_set(std::size_t exact_depth) const {
    const std::size_t token_length = std::min<std::size_t>(word_reader_.bytes_in_token(), kTokenLengthBuckets - 1);
    const std::size_t previous_class = recent_classes_[0].coarse;
    return (previous_class * kTokenLengthBuckets + token_length) * kDepthClasses + exact_depth;
  }

  // The most previous words named exactly by a level found (topic levels aside).
  std::size_t exact_word_depth() const {
    std::size_t depth = 0;
    for (std::size_t level = 0; level < tree_.level_count(); ++level) {
      const TreeLevelSpec& spec = tree_.spec(level);
      if (tree_.found(level) && !spec.topic && spec.class_words == 0) {
        depth = std::max(depth, spec.exact_words);
      }
    }
    return depth;
  }

  // The most previous words named by class alone in a level found.
  std::size_t class_word_depth() const {
    std::size_t depth = 0;
    for (std::size_t level = 0; level < tree_.level_count(); ++level) {
      const TreeLevelSpec& spec = tree_.spec(level);
      if (tree_.found(level) && !spec.topic && spec.exact_words == 0) {
        depth = std::max(depth, spec.class_words);
      }
    }
    return depth;
  }

  std::size_t situation_weight_set_count() const {
    return (byte_levels_.max_order() + 1) * kConfidenceClasses * kDepthClasses * kDepthClasses;
  }

  static std::size_t word_weight_set_count() {
    return kCoarseClassesWithRare * kTokenLengthBuckets * kDepthClasses;
  }

  static bool tree_uses_classes(const std::vector<TreeLevelSpec>& tree_levels) {
    for (const TreeLevelSpec& spec : tree_levels) {
      if (spec.class_words > 0) {
        return true;
      }
    }
    return false;
  }

  ByteLevels byte_levels_;
  ContextTree tree_;
  bool uses_classes_;
  // Only when the tree reads classes.
  std::unique_ptr<WordSpace> word_space_;
  WordReader word_reader_;
  DistributionMixer situation_mixer_;
  DistributionMixer word_mixer_;
  std::vector<double> mixer_inputs_;
  std::vector<std::uint64_t> tree_hashes_;
  ByteProbabilities byte_level_{};
  std::size_t situation_weight_set_ = 0;
  std::size_t word_weight_set_ = 0;
  ByteProbabilities situation_blend_{};
  ByteProbabilities word_blend_{};
  std::uint64_t learned_byte_count_ = 0;

  // Most recent first.
  std::array<std::uint64_t, kWordHistory> recent_words_{};
  std::array<WordClasses, kWordHistory> recent_classes_{};
  std::uint64_t words_seen_ = 0;
  TopicTracker topic_tracker_;
};

}  // namespace

LM_REGISTER_DESIGN(similarity_pages, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<SimilarityPages>(settings, kSimilarityTree);
});

LM_REGISTER_DESIGN(similarity_pages_exact_only, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<SimilarityPages>(settings, kExactOnlyTree);
});

}  // namespace localmind::contest::similarity_pages
