// sparse_memory: Kanerva's sparse distributed memory over a sparse
// distributed code of the recent context, learning locally while it reads.
//
// - The context is a sparse binary code (context_code.h): exact coordinates
//   for recent bytes, coarser case-folded ones for the same positions, and
//   word coordinates. Similar contexts share many of their active coordinates.
// - Hard locations follow Jaeckel's selected-coordinate design: each address
//   family selects some coordinates, and the context activates the one
//   location per family whose address matches them. Families with few or
//   coarse coordinates generalize across similar contexts; families with many
//   exact ones remember specifics. Low families are dense tables, the rest
//   share one large hashed store that uses most of the RAM limit.
// - Each location holds next-byte counters. The prediction combines the
//   activated locations' counters with a learned count map per family and a
//   single-layer mixer per bit of the byte (bit_mixing.h).
// - Learning updates only the activated locations (allocating missing ones),
//   the count map entries and mixer weights that were used. With learning off
//   nothing changes.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "contest/designs/sparse_memory/bit_mixing.h"
#include "contest/designs/sparse_memory/context_code.h"
#include "contest/designs/sparse_memory/location_store.h"
#include "contest/predictor.h"

namespace localmind::contest {
namespace {

using sparse_memory::CountMap;
using sparse_memory::ContextCode;
using sparse_memory::FamilySpec;
using sparse_memory::Location;
using sparse_memory::LocationStore;
using sparse_memory::LogitTable;
using sparse_memory::Mixer;
using sparse_memory::MixerInput;
using sparse_memory::LogisticTable;
using sparse_memory::ProbabilityRefiner;
using sparse_memory::kNodeCount;

constexpr std::size_t kByteValues = 256;
constexpr std::size_t kBitsPerByte = 8;

// Dense families: no hashing, every context has its own row of 256 counters.
// Order 0 has one row, order 1 one per last byte, order 2 one per last pair.
constexpr std::size_t kDenseFamilyCount = 3;
constexpr std::array<std::size_t, kDenseFamilyCount> kDenseRows = {1, 256, 65536};
constexpr std::uint32_t kDenseCountLimit = 65535;

// Hashed families, from the most general to the most specific.
constexpr std::array kHashedFamilies = {
    FamilySpec{.first_distance = 1, .exact_bytes = 3},
    FamilySpec{.first_distance = 1, .exact_bytes = 4},
    FamilySpec{.first_distance = 1, .exact_bytes = 5},
    FamilySpec{.first_distance = 1, .exact_bytes = 6},
    FamilySpec{.first_distance = 1, .exact_bytes = 8},
    FamilySpec{.first_distance = 1, .exact_bytes = 12},
    FamilySpec{.first_distance = 1, .exact_bytes = 1, .words = 1},
    FamilySpec{.first_distance = 1, .exact_bytes = 1, .words = 2},
    FamilySpec{.first_distance = 1, .exact_bytes = 1, .words = 3},
    FamilySpec{.first_distance = 2, .exact_bytes = 2},
    FamilySpec{.first_distance = 1, .exact_bytes = 1, .folded_bytes = 3},
};
constexpr std::size_t kHashedFamilyCount = kHashedFamilies.size();
constexpr std::size_t kFamilyCount = kDenseFamilyCount + kHashedFamilyCount;
constexpr std::uint16_t kLocationCountLimit = 255;

// Per family: the learned count map's value and the plain count ratio. Plus one bias input.
constexpr std::size_t kInputsPerFamily = 2;
constexpr std::size_t kInputCount = kFamilyCount * kInputsPerFamily + 1;
constexpr float kBiasInput = 1.0F;
constexpr float kRatioPseudoCount = 0.4F;
constexpr std::uint32_t kCountMapLearningLimit = 1023;
// Count maps per family can also depend on the bit depth, in this many groups.
constexpr std::size_t kCountMapDepthGroups = 1;

// One weight set per (number of hashed families that found a location, bit depth).
constexpr std::size_t kMixerWeightSets = (kHashedFamilyCount + 1) * kBitsPerByte;
// A second mixer with one weight set per node of the byte tree; the two
// mixers' logits are averaged, since each sees a different situation.
constexpr std::size_t kNodeMixerWeightSets = kNodeCount;
constexpr float kStartingMixerWeight = 0.15F;
constexpr float kMixerLearningRate = 0.001F;

// The refiner's context is the last byte and the node, so it can correct
// the mixer differently after, say, a space than inside a word.
constexpr std::size_t kRefinerByteContexts = 256;
constexpr std::size_t kRefinerContexts = kRefinerByteContexts * kNodeCount;
constexpr float kRefinerLearningRate = 0.02F;
// The final probability leans on the refiner but keeps some of the mixer's.
constexpr float kRefinerShare = 0.5F;

// Keeps every byte's probability above zero however sure the mixer is.
constexpr float kMinimumNodeProbability = 1.0F / 8192.0F;

// The hashed store gets this share of the RAM limit; the rest covers dense
// tables, maps and the program itself.
constexpr double kStoreShareOfRamLimit = 0.75;

// What one family's activated location knows at one node of the byte tree:
// how often its byte counters went left and right there.
struct NodeEvidence {
  std::uint32_t family = 0;
  std::uint32_t went_left = 0;
  std::uint32_t went_right = 0;
};

// Every family's evidence at one node. Most families know nothing about
// most nodes, so only those that do are listed.
struct NodeState {
  std::array<NodeEvidence, kFamilyCount> evidence{};
  std::size_t evidence_count = 0;
  std::array<MixerInput, kInputCount> inputs{};
  std::size_t input_count = 0;
};

class SparseMemory : public Predictor {
 public:
  explicit SparseMemory(const DesignSettings& settings)
      : store_(hashed_store_bytes(settings.ram_limit_bytes)),
        count_map_(kFamilyCount * kCountMapDepthGroups, kCountMapLearningLimit),
        mixer_(kInputCount, kMixerWeightSets, kStartingMixerWeight),
        node_mixer_(kInputCount, kNodeMixerWeightSets, kStartingMixerWeight),
        refiner_(kRefinerContexts, kRefinerLearningRate) {
    for (std::size_t family = 0; family < kDenseFamilyCount; ++family) {
      dense_counts_[family].assign(kDenseRows[family] * kByteValues, 0);
    }
    compute_addresses();
  }

  void predict(ByteProbabilities& probabilities) override {
    find_active_locations();
    gather_node_counts();
    predict_every_node();
    fill_byte_probabilities(probabilities);
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      learn_mixing(actual_byte);
      learn_locations(actual_byte);
    }
    context_.push(actual_byte);
    compute_addresses();
  }

  std::size_t learned_bytes() const override {
    std::size_t total =
        store_.memory_bytes() + count_map_.memory_bytes() + mixer_.memory_bytes() + node_mixer_.memory_bytes() +
        refiner_.memory_bytes();
    for (const auto& counts : dense_counts_) {
      total += counts.size() * sizeof(std::uint16_t);
    }
    return total;
  }

 private:
  static std::size_t hashed_store_bytes(std::size_t ram_limit_bytes) {
    std::size_t dense_bytes = 0;
    for (const std::size_t rows : kDenseRows) {
      dense_bytes += rows * kByteValues * sizeof(std::uint16_t);
    }
    const auto share = static_cast<std::size_t>(static_cast<double>(ram_limit_bytes) * kStoreShareOfRamLimit);
    return share - dense_bytes;
  }

  void compute_addresses() {
    for (std::size_t family = 0; family < kHashedFamilyCount; ++family) {
      addresses_[family] = context_.address(kHashedFamilies[family], family);
    }
    dense_rows_[0] = 0;
    dense_rows_[1] = context_.byte_at(1);
    dense_rows_[2] = static_cast<std::size_t>(context_.byte_at(1)) | static_cast<std::size_t>(context_.byte_at(2)) << 8;
  }

  void find_active_locations() {
    found_location_count_ = 0;
    for (std::size_t family = 0; family < kHashedFamilyCount; ++family) {
      active_locations_[family] = store_.find(addresses_[family]);
      if (active_locations_[family] != nullptr) {
        ++found_location_count_;
      }
    }
  }

  void gather_node_counts() {
    for (NodeState& state : nodes_) {
      state.evidence_count = 0;
    }
    for (std::size_t family = 0; family < kDenseFamilyCount; ++family) {
      const std::uint16_t* row = &dense_counts_[family][dense_rows_[family] * kByteValues];
      gather_dense_row(row, family);
    }
    for (std::size_t family = 0; family < kHashedFamilyCount; ++family) {
      if (active_locations_[family] != nullptr) {
        gather_location(*active_locations_[family], kDenseFamilyCount + family);
      }
    }
  }

  // Sums the row bottom-up: each node's left and right counts are the
  // totals of its two subtrees.
  void gather_dense_row(const std::uint16_t* row, std::size_t family) {
    std::array<std::uint32_t, 2 * kByteValues> subtree{};
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      subtree[kByteValues + byte] = row[byte];
    }
    for (std::size_t node = kByteValues - 1; node >= 1; --node) {
      subtree[node] = subtree[2 * node] + subtree[2 * node + 1];
      if (subtree[node] == 0) {
        continue;
      }
      NodeState& state = nodes_[node];
      state.evidence[state.evidence_count] = {static_cast<std::uint32_t>(family), subtree[2 * node], subtree[2 * node + 1]};
      ++state.evidence_count;
    }
  }

  // Walks each stored symbol's path; the family's entry at a node is the
  // last one listed there if an earlier symbol of this location already
  // passed through it.
  void gather_location(const Location& location, std::size_t family) {
    const auto family_id = static_cast<std::uint32_t>(family);
    for (std::size_t slot = 0; slot < location.symbol_count; ++slot) {
      const std::uint32_t count = location.counts[slot];
      std::size_t node = 1;
      for (std::size_t depth = 0; depth < kBitsPerByte; ++depth) {
        const std::size_t bit = (location.symbols[slot] >> (kBitsPerByte - 1 - depth)) & 1U;
        NodeEvidence& evidence = family_evidence_at(node, family_id);
        if (bit == 0) {
          evidence.went_left += count;
        } else {
          evidence.went_right += count;
        }
        node = 2 * node + bit;
      }
    }
  }

  NodeEvidence& family_evidence_at(std::size_t node, std::uint32_t family_id) {
    NodeState& state = nodes_[node];
    if (state.evidence_count > 0 && state.evidence[state.evidence_count - 1].family == family_id) {
      return state.evidence[state.evidence_count - 1];
    }
    state.evidence[state.evidence_count] = {family_id, 0, 0};
    ++state.evidence_count;
    return state.evidence[state.evidence_count - 1];
  }

  void predict_every_node() {
    for (std::size_t node = 1; node < kNodeCount; ++node) {
      NodeState& state = nodes_[node];
      fill_node_inputs(node, state);
      const float by_found = mixer_.mix(state.inputs.data(), state.input_count, weight_set(node));
      const float by_node = node_mixer_.mix(state.inputs.data(), state.input_count, node);
      mixer_probabilities_[node] = logistic_(by_found);
      node_mixer_probabilities_[node] = logistic_(by_node);
      const float mixed = (by_found + by_node) * 0.5F;
      refiner_readings_[node] = refiner_.refine(mixed, refiner_context(node));
      const float combined = logistic_(mixed) * (1.0F - kRefinerShare) +
                             refiner_readings_[node].probability * kRefinerShare;
      node_probabilities_[node] = std::clamp(combined, kMinimumNodeProbability, 1.0F - kMinimumNodeProbability);
    }
  }

  void fill_node_inputs(std::size_t node, NodeState& state) const {
    const std::size_t depth = depth_of(node);
    state.input_count = 0;
    for (std::size_t item = 0; item < state.evidence_count; ++item) {
      const NodeEvidence& evidence = state.evidence[item];
      const std::size_t entry =
          count_map_.index(count_map_context(evidence.family, depth), evidence.went_left, evidence.went_right);
      const float ratio = (static_cast<float>(evidence.went_right) + kRatioPseudoCount) /
                          (static_cast<float>(evidence.went_left + evidence.went_right) + 2.0F * kRatioPseudoCount);
      const auto first_input = static_cast<std::uint32_t>(evidence.family * kInputsPerFamily);
      state.inputs[state.input_count] = {first_input, logit_(count_map_.probability(entry))};
      state.inputs[state.input_count + 1] = {first_input + 1, logit_(ratio)};
      state.input_count += kInputsPerFamily;
    }
    state.inputs[state.input_count] = {static_cast<std::uint32_t>(kInputCount - 1), kBiasInput};
    ++state.input_count;
  }

  // The tree's leaf probabilities: each byte's probability is the product
  // of the choices on its path, so they add up to 1 by construction.
  void fill_byte_probabilities(ByteProbabilities& probabilities) const {
    std::array<double, 2 * kByteValues> path_probability{};
    path_probability[1] = 1.0;
    for (std::size_t node = 1; node < kNodeCount; ++node) {
      const double right = node_probabilities_[node];
      path_probability[2 * node] = path_probability[node] * (1.0 - right);
      path_probability[2 * node + 1] = path_probability[node] * right;
    }
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      probabilities[byte] = path_probability[kByteValues + byte];
    }
  }

  void learn_mixing(std::uint8_t actual_byte) {
    std::size_t node = 1;
    for (std::size_t depth = 0; depth < kBitsPerByte; ++depth) {
      const int bit = (actual_byte >> (kBitsPerByte - 1 - depth)) & 1;
      const NodeState& state = nodes_[node];
      const float error = static_cast<float>(bit) - mixer_probabilities_[node];
      mixer_.learn(state.inputs.data(), state.input_count, weight_set(node), error, kMixerLearningRate);
      const float node_error = static_cast<float>(bit) - node_mixer_probabilities_[node];
      node_mixer_.learn(state.inputs.data(), state.input_count, node, node_error, kMixerLearningRate);
      refiner_.learn(refiner_readings_[node], bit);
      learn_count_maps(state, depth, bit);
      node = 2 * node + static_cast<std::size_t>(bit);
    }
  }

  void learn_count_maps(const NodeState& state, std::size_t depth, int bit) {
    for (std::size_t item = 0; item < state.evidence_count; ++item) {
      const NodeEvidence& evidence = state.evidence[item];
      count_map_.learn(count_map_.index(count_map_context(evidence.family, depth), evidence.went_left, evidence.went_right),
                       bit);
    }
  }

  void learn_locations(std::uint8_t actual_byte) {
    for (std::size_t family = 0; family < kDenseFamilyCount; ++family) {
      increment_dense(dense_counts_[family], dense_rows_[family], actual_byte);
    }
    for (std::size_t family = 0; family < kHashedFamilyCount; ++family) {
      store_.find_or_allocate(addresses_[family]).observe(actual_byte, kLocationCountLimit);
    }
  }

  static void increment_dense(std::vector<std::uint16_t>& counts, std::size_t row, std::uint8_t actual_byte) {
    std::uint16_t* row_counts = &counts[row * kByteValues];
    ++row_counts[actual_byte];
    if (row_counts[actual_byte] < kDenseCountLimit) {
      return;
    }
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      row_counts[byte] = static_cast<std::uint16_t>((row_counts[byte] + 1U) / 2U);
    }
  }

  std::size_t weight_set(std::size_t node) const { return found_location_count_ * kBitsPerByte + depth_of(node); }

  std::size_t refiner_context(std::size_t node) const {
    return (dense_rows_[1] % kRefinerByteContexts) * kNodeCount + node;
  }

  static std::size_t count_map_context(std::size_t family, std::size_t depth) {
    return family * kCountMapDepthGroups + depth * kCountMapDepthGroups / kBitsPerByte;
  }

  static std::size_t depth_of(std::size_t node) { return static_cast<std::size_t>(std::bit_width(node) - 1); }

  ContextCode context_;
  LocationStore store_;
  CountMap count_map_;
  Mixer mixer_;
  Mixer node_mixer_;
  ProbabilityRefiner refiner_;
  LogitTable logit_;
  LogisticTable logistic_;
  std::array<std::vector<std::uint16_t>, kDenseFamilyCount> dense_counts_;

  std::array<std::uint64_t, kHashedFamilyCount> addresses_{};
  std::array<std::size_t, kDenseFamilyCount> dense_rows_{};
  std::array<const Location*, kHashedFamilyCount> active_locations_{};
  std::size_t found_location_count_ = 0;
  std::array<NodeState, kNodeCount> nodes_{};
  std::array<float, kNodeCount> mixer_probabilities_{};
  std::array<float, kNodeCount> node_mixer_probabilities_{};
  std::array<ProbabilityRefiner::Reading, kNodeCount> refiner_readings_{};
  std::array<float, kNodeCount> node_probabilities_{};
};

}  // namespace

LM_REGISTER_DESIGN(sparse_memory, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<SparseMemory>(settings);
});

}  // namespace localmind::contest
