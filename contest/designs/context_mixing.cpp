// Context mixing design, in the family of the PAQ / lpaq compressors
// (Mahoney). The next byte is predicted as 8 binary decisions, most
// significant bit first. Many models each look at a different context of
// the text (the last 0..7 bytes, the current and previous word, a long
// match); each keeps adaptive bit counters for the byte
// tree in large tables. A single-layer logistic mixer combines their
// stretched predictions, learning online from its own error, and two
// adaptive probability maps refine the result.
//
// predict() needs all 256 byte probabilities: the probability of a byte is
// the product of its 8 bit decisions. The high nibble's 15 nodes are always
// mixed; a low nibble's 15 nodes are mixed only when its high nibble is
// likely enough to matter, otherwise they come from the order-2 counters
// alone. That made predict() about twice as fast as mixing all 255 nodes
// while the distribution stays exact for the model as defined.
//
// With learning off nothing is updated: counters, maps, mixer and match
// history all stay frozen.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "contest/designs/context_mixing/bit_counter.h"
#include "contest/designs/context_mixing/counter_map.h"
#include "contest/designs/context_mixing/logistic.h"
#include "contest/designs/context_mixing/match_model.h"
#include "contest/designs/context_mixing/mixer.h"
#include "contest/designs/context_mixing/node_tables.h"
#include "contest/designs/context_mixing/probability_map.h"
#include "contest/predictor.h"

namespace localmind::contest::context_mixing {
namespace {

// Directly indexed contexts first, then hashed ones. Each has its own table.
enum CounterModel : std::size_t {
  kOrder0,
  kOrder1,
  kOrder2,
  kOrder3,
  kOrder4,
  kOrder5,
  kOrder6,
  kOrder7,
  kWord,
  kWordPair,
  kCounterModelCount
};
constexpr std::size_t kDirectModelCount = kOrder2 + 1;
constexpr std::size_t kHashedModelCount = kCounterModelCount - kDirectModelCount;
constexpr std::size_t kOrder1Contexts = 256;
constexpr std::size_t kOrder2Contexts = 256 * 256;

// Every counter model gives one mixer input: what its counter map learned
// its counter's state means (the counter's own probability as a second
// input measured slightly worse and slower). Then the match model, a bias.
constexpr std::size_t kMatchInput = kCounterModelCount;
constexpr std::size_t kBiasInput = kMatchInput + 1;
// Rounded up to whole mixer lanes; the padding inputs stay 0.
constexpr std::size_t kInputCount = (kBiasInput + kMixerLanes) / kMixerLanes * kMixerLanes;
constexpr float kBiasValue = 1.0F;

// Table sizes, as powers of two. One hashed bucket is 64 bytes, so 21 bits
// is 128 MB. Longer contexts have more distinct values, so larger tables.
constexpr std::array<int, kHashedModelCount> kHashedTableBits = {
    20,  // order 3
    21,  // order 4
    22,  // order 5
    22,  // order 6
    22,  // order 7
    21,  // word
    22,  // word pair
};
constexpr int kMatchHistoryBits = 27;
constexpr int kMatchIndexBits = 22;
// Part of the RAM limit the hashed tables and the match model may take.
// The sizes above take about 0.73 of the 2 GB limit, so with the full limit
// they are kept; with less (as a member of the combined design) the largest
// is halved until they fit. The direct tables (about 70 MB) stay as they are.
constexpr double kScaledShareOfRamLimit = 0.74;
// Below this a table is too small to be worth halving further.
constexpr int kSmallestHalvedTableBits = 16;
constexpr std::size_t kMatchHistoryBytesPerEntry = 1;
constexpr std::size_t kMatchIndexBytesPerEntry = sizeof(std::uint64_t);

// Mixer weight sets: one per tree node, number of known plain orders
// (orders 3 to 7 whose context has been seen) and coarse match state.
constexpr std::size_t kKnownOrderBands = kOrder7 - kOrder3 + 2;
constexpr std::size_t kMatchSelectorBands = 4;
constexpr std::size_t kMatchSelectorShortLength = 8;
constexpr std::size_t kMatchSelectorMediumLength = 16;
constexpr float kMixerInitialWeight = 0.15F;
constexpr float kMixerLearningRate = 0.0005F;

// Two maps refine the mixer output: one in the context of the last byte
// and node, one in the context of the last two bytes (hashed) and node.
constexpr std::size_t kOrder1MapContexts = 256 * kNodeCount;
constexpr int kOrder2MapHashBits = 10;
constexpr std::size_t kOrder2MapContexts = (std::size_t{1} << kOrder2MapHashBits) * kNodeCount;
constexpr float kProbabilityMapRate = 0.0025F;
// Final bit probability = (mixer + share * each map) / (1 + 2 * share).
constexpr float kMapShare = 1.0F;

// A low nibble is mixed only if its high nibble has at least this
// probability; below it, the few bits it could save cost a full mix.
constexpr double kMixNibbleThreshold = 1.0 / 1024.0;

// No bit decision is ever certain, so no byte gets probability 0.
constexpr float kMinimumBitProbability = 1.0F / 16384.0F;

// Table sizes after fitting them into the design's share of the RAM limit.
struct TableBits {
  std::array<int, kHashedModelCount> hashed = kHashedTableBits;
  int match_history = kMatchHistoryBits;
  int match_index = kMatchIndexBits;
};

// Halves the largest table that may still shrink until all fit the budget.
TableBits fit_table_bits(std::size_t ram_limit_bytes) {
  // The hashed tables, then the match history, then the match index.
  std::vector<int> table_bits(kHashedTableBits.begin(), kHashedTableBits.end());
  std::vector<std::size_t> entry_bytes(kHashedModelCount, sizeof(NibbleBucket));
  table_bits.push_back(kMatchHistoryBits);
  entry_bytes.push_back(kMatchHistoryBytesPerEntry);
  table_bits.push_back(kMatchIndexBits);
  entry_bytes.push_back(kMatchIndexBytesPerEntry);

  const auto budget = static_cast<std::size_t>(static_cast<double>(ram_limit_bytes) * kScaledShareOfRamLimit);
  while (true) {
    std::size_t total_bytes = 0;
    std::size_t largest = table_bits.size();
    std::size_t largest_bytes = 0;
    for (std::size_t table = 0; table < table_bits.size(); ++table) {
      const std::size_t bytes = (std::size_t{1} << table_bits[table]) * entry_bytes[table];
      total_bytes += bytes;
      if (table_bits[table] > kSmallestHalvedTableBits && bytes > largest_bytes) {
        largest = table;
        largest_bytes = bytes;
      }
    }
    if (total_bytes <= budget) {
      break;
    }
    if (largest == table_bits.size()) {
      throw std::invalid_argument("context_mixing: tables cannot be made small enough for the RAM budget");
    }
    --table_bits[largest];
  }

  TableBits fitted;
  std::copy_n(table_bits.begin(), kHashedModelCount, fitted.hashed.begin());
  fitted.match_history = table_bits[kHashedModelCount];
  fitted.match_index = table_bits[kHashedModelCount + 1];
  return fitted;
}

// Where a nibble's 15 counters come from, for every model.
using ModelNibbles = std::array<const NibbleCounters*, kCounterModelCount>;

class ContextMixing : public Predictor {
 public:
  explicit ContextMixing(const DesignSettings& settings) : ContextMixing(fit_table_bits(settings.ram_limit_bytes)) {}

 private:
  // Delegated to, so the fitted sizes are worked out once before any table is made.
  explicit ContextMixing(const TableBits& table_bits)
      : direct_{DirectNodeTable(1), DirectNodeTable(kOrder1Contexts), DirectNodeTable(kOrder2Contexts)},
        match_(table_bits.match_history, table_bits.match_index),
        mixer_(kInputCount, kNodeCount * kKnownOrderBands * kMatchSelectorBands, kMixerInitialWeight),
        order1_map_(kOrder1MapContexts, logistic_),
        order2_map_(kOrder2MapContexts, logistic_) {
    hashed_.reserve(kHashedModelCount);
    for (std::size_t model = 0; model < kHashedModelCount; ++model) {
      hashed_.emplace_back(table_bits.hashed[model]);
    }
    counter_maps_.reserve(kCounterModelCount);
    for (std::size_t model = 0; model < kCounterModelCount; ++model) {
      counter_maps_.emplace_back(logistic_);
    }
    for (std::size_t node = 1; node < kNodeCount; ++node) {
      inputs_[node][kBiasInput] = kBiasValue;
    }
    compute_contexts();
  }

 public:
  void predict(ByteProbabilities& probabilities) override {
    match_.gather(logistic_, match_stretches_);
    predict_high_nibble();
    const std::array<double, kNibbleValues> nibble_probabilities = high_nibble_probabilities();
    for (std::size_t nibble = 0; nibble < kNibbleValues; ++nibble) {
      if (nibble_probabilities[nibble] >= kMixNibbleThreshold) {
        predict_low_nibble(nibble);
      } else {
        estimate_low_nibble(nibble);
      }
    }
    spread_over_bytes(probabilities);
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      learn(actual_byte);
    }
    move_context(actual_byte);
    match_.advance(actual_byte, learning);
    compute_contexts();
  }

  std::size_t learned_bytes() const override {
    std::size_t total = match_.size_bytes() + mixer_.size_bytes() + order1_map_.size_bytes() + order2_map_.size_bytes();
    for (const DirectNodeTable& table : direct_) {
      total += table.size_bytes();
    }
    for (const HashedNibbleTable& table : hashed_) {
      total += table.size_bytes();
    }
    for (const CounterMap& map : counter_maps_) {
      total += map.size_bytes();
    }
    return total;
  }

 private:
  void predict_high_nibble() {
    ModelNibbles nibbles{};
    known_orders_ = 0;
    for (std::size_t model = 0; model < kCounterModelCount; ++model) {
      nibbles[model] = high_nibble_of(model);
      if (nibbles[model] != nullptr && model >= kOrder3 && model <= kOrder7) {
        ++known_orders_;
      }
    }
    for (std::size_t local = 1; local <= kNibbleNodes; ++local) {
      mix_node(high_nibble_node(local), local, nibbles);
    }
  }

  void predict_low_nibble(std::size_t high_nibble) {
    ModelNibbles nibbles{};
    for (std::size_t model = 0; model < kCounterModelCount; ++model) {
      nibbles[model] = low_nibble_of(model, high_nibble);
    }
    for (std::size_t local = 1; local <= kNibbleNodes; ++local) {
      mix_node(low_nibble_node(high_nibble, local), local, nibbles);
    }
  }

  // An unlikely nibble's low bits come straight from the order-2 counters
  // (order 1 where order 2 never saw the node).
  void estimate_low_nibble(std::size_t high_nibble) {
    const NibbleCounters& order2 = *direct_[kOrder2].low_nibble(contexts_[kOrder2], high_nibble);
    const NibbleCounters& order1 = *direct_[kOrder1].low_nibble(contexts_[kOrder1], high_nibble);
    for (std::size_t local = 1; local <= kNibbleNodes; ++local) {
      const std::size_t node = low_nibble_node(high_nibble, local);
      mixed_[node] = false;
      const BitCounter& chosen = order2[local - 1].count != 0 ? order2[local - 1] : order1[local - 1];
      const float probability = static_cast<float>(chosen.probability) / 65536.0F;
      node_probability_[node] = std::clamp(probability, kMinimumBitProbability, 1.0F - kMinimumBitProbability);
    }
  }

  const NibbleCounters* high_nibble_of(std::size_t model) const {
    if (model < kDirectModelCount) {
      return direct_[model].high_nibble(contexts_[model]);
    }
    return hashed_[model - kDirectModelCount].high_nibble(contexts_[model]);
  }

  const NibbleCounters* low_nibble_of(std::size_t model, std::size_t high_nibble) const {
    if (model < kDirectModelCount) {
      return direct_[model].low_nibble(contexts_[model], high_nibble);
    }
    return hashed_[model - kDirectModelCount].low_nibble(contexts_[model], high_nibble);
  }

  // Fills the node's mixer inputs from every model's counter, mixes them
  // and refines the result. A model that never saw the node reads as an
  // unvisited counter, whose meaning its counter map also learns.
  void mix_node(std::size_t node, std::size_t local, const ModelNibbles& nibbles) {
    std::array<float, kInputCount>& inputs = inputs_[node];
    for (std::size_t model = 0; model < kCounterModelCount; ++model) {
      BitCounter counter{};
      if (nibbles[model] != nullptr) {
        counter = (*nibbles[model])[local - 1];
      }
      node_counters_[node][model] = counter;
      inputs[model] = counter_maps_[model].stretched(counter);
    }
    inputs[kMatchInput] = match_stretches_[node];

    const float mixed = mixer_.dot(inputs.data(), mixer_selector(node));
    mixer_probability_[node] = logistic_.squash(mixed);
    const std::size_t order1_context = contexts_[kOrder1] * kNodeCount + node;
    const float order1_refined = order1_map_.refine(mixed, order1_context, order1_map_slots_[node]);
    const std::size_t order2_context = order2_map_bucket_ * kNodeCount + node;
    const float order2_refined = order2_map_.refine(mixed, order2_context, order2_map_slots_[node]);
    const float combined =
        (mixer_probability_[node] + kMapShare * (order1_refined + order2_refined)) / (1.0F + 2.0F * kMapShare);
    node_probability_[node] = std::clamp(combined, kMinimumBitProbability, 1.0F - kMinimumBitProbability);
    mixed_[node] = true;
  }

  std::array<double, kNibbleValues> high_nibble_probabilities() const {
    std::array<double, 2 * kNibbleValues> reach{};
    reach[1] = 1.0;
    for (std::size_t node = 1; node < kNibbleValues; ++node) {
      const double one = node_probability_[node];
      reach[node * 2] = reach[node] * (1.0 - one);
      reach[node * 2 + 1] = reach[node] * one;
    }
    std::array<double, kNibbleValues> nibbles{};
    for (std::size_t nibble = 0; nibble < kNibbleValues; ++nibble) {
      nibbles[nibble] = reach[kNibbleValues + nibble];
    }
    return nibbles;
  }

  // Walks the byte tree: each node passes its share on to its two children.
  void spread_over_bytes(ByteProbabilities& probabilities) const {
    std::array<double, 2 * kNodeCount> reach{};
    reach[1] = 1.0;
    for (std::size_t node = 1; node < kNodeCount; ++node) {
      const double one = node_probability_[node];
      reach[node * 2] = reach[node] * (1.0 - one);
      reach[node * 2 + 1] = reach[node] * one;
    }
    double total = 0.0;
    for (std::size_t byte = 0; byte < 256; ++byte) {
      total += reach[kNodeCount + byte];
    }
    for (std::size_t byte = 0; byte < 256; ++byte) {
      probabilities[byte] = reach[kNodeCount + byte] / total;
    }
  }

  // Along the actual byte's path: the mixer, the map and the counter maps
  // learn from their error at each mixed node, then every model's counters
  // learn the byte.
  void learn(std::uint8_t actual_byte) {
    std::size_t node = 1;
    for (int shift = kBitsPerByte - 1; shift >= 0; --shift) {
      const int bit = (actual_byte >> shift) & 1;
      if (mixed_[node]) {
        learn_node(node, bit);
      }
      node = node * 2 + static_cast<std::size_t>(bit);
    }
    for (std::size_t model = 0; model < kDirectModelCount; ++model) {
      direct_[model].update(contexts_[model], actual_byte, rates_);
    }
    for (std::size_t model = kDirectModelCount; model < kCounterModelCount; ++model) {
      hashed_[model - kDirectModelCount].update(contexts_[model], actual_byte, rates_);
    }
    match_.learn(actual_byte, rates_);
  }

  void learn_node(std::size_t node, int bit) {
    const float error = static_cast<float>(bit) - mixer_probability_[node];
    mixer_.update(inputs_[node].data(), mixer_selector(node), error, kMixerLearningRate);
    order1_map_.update(order1_map_slots_[node], bit, kProbabilityMapRate);
    order2_map_.update(order2_map_slots_[node], bit, kProbabilityMapRate);
    for (std::size_t model = 0; model < kCounterModelCount; ++model) {
      counter_maps_[model].update(node_counters_[node][model], bit, logistic_);
    }
  }

  std::size_t mixer_selector(std::size_t node) const {
    std::size_t match_band = 0;
    if (match_.has_prediction()) {
      match_band = 3;
      if (match_.length_band() < kMatchSelectorShortLength) {
        match_band = 1;
      } else if (match_.length_band() < kMatchSelectorMediumLength) {
        match_band = 2;
      }
    }
    return (node * kKnownOrderBands + known_orders_) * kMatchSelectorBands + match_band;
  }

  void move_context(std::uint8_t actual_byte) {
    recent_bytes_ = (recent_bytes_ << 8) | actual_byte;
    const bool is_upper = actual_byte >= 'A' && actual_byte <= 'Z';
    const bool is_lower = actual_byte >= 'a' && actual_byte <= 'z';
    if (is_upper || is_lower) {
      // Case folded, so "The" and "the" share what they learned.
      const std::uint8_t folded = is_upper ? static_cast<std::uint8_t>(actual_byte + ('a' - 'A')) : actual_byte;
      current_word_hash_ = combine_hash(current_word_hash_, folded);
      return;
    }
    if (current_word_hash_ != 0) {
      previous_word_hash_ = current_word_hash_;
      current_word_hash_ = 0;
    }
  }

  void compute_contexts() {
    contexts_[kOrder0] = 0;
    contexts_[kOrder1] = recent_bytes_ & 0xFF;
    contexts_[kOrder2] = recent_bytes_ & 0xFFFF;
    contexts_[kOrder3] = order_hash(kOrder3, 3);
    contexts_[kOrder4] = order_hash(kOrder4, 4);
    contexts_[kOrder5] = order_hash(kOrder5, 5);
    contexts_[kOrder6] = order_hash(kOrder6, 6);
    contexts_[kOrder7] = order_hash(kOrder7, 7);
    const std::uint64_t last_byte = recent_bytes_ & 0xFF;
    contexts_[kWord] = combine_hash(combine_hash(kWord, current_word_hash_), last_byte);
    const std::uint64_t word_pair = combine_hash(current_word_hash_, previous_word_hash_);
    contexts_[kWordPair] = combine_hash(combine_hash(kWordPair, word_pair), last_byte);
    const std::uint64_t order2_map_mask = (std::uint64_t{1} << kOrder2MapHashBits) - 1;
    order2_map_bucket_ = static_cast<std::size_t>(mix_hash(contexts_[kOrder2]) & order2_map_mask);
  }

  std::uint64_t order_hash(std::size_t model, int order) const {
    const std::uint64_t mask = (std::uint64_t{1} << (8 * order)) - 1;
    return combine_hash(model, recent_bytes_ & mask);
  }

  Logistic logistic_;
  CounterRates rates_;
  std::array<DirectNodeTable, kDirectModelCount> direct_;
  std::vector<HashedNibbleTable> hashed_;
  std::vector<CounterMap> counter_maps_;
  MatchModel match_;
  Mixer mixer_;
  ProbabilityMap order1_map_;
  ProbabilityMap order2_map_;

  std::uint64_t recent_bytes_ = 0;
  std::uint64_t current_word_hash_ = 0;
  std::uint64_t previous_word_hash_ = 0;
  // Direct table index or hash of every model's current context.
  std::array<std::uint64_t, kCounterModelCount> contexts_{};
  std::size_t known_orders_ = 0;
  std::size_t order2_map_bucket_ = 0;

  // Per-node results of the last predict(), reused by learn().
  NodeStretches match_stretches_{};
  std::array<std::array<BitCounter, kCounterModelCount>, kNodeCount> node_counters_{};
  std::array<std::array<float, kInputCount>, kNodeCount> inputs_{};
  std::array<float, kNodeCount> mixer_probability_{};
  std::array<float, kNodeCount> node_probability_{};
  std::array<ProbabilityMapSlot, kNodeCount> order1_map_slots_{};
  std::array<ProbabilityMapSlot, kNodeCount> order2_map_slots_{};
  std::array<bool, kNodeCount> mixed_{};
};

}  // namespace

LM_REGISTER_DESIGN(context_mixing, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<ContextMixing>(settings);
});

}  // namespace localmind::contest::context_mixing
