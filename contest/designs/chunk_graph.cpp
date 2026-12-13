// Design "chunk_graph": a growing, hierarchical memory of chunks.
//
// Three parts predict every byte together:
// 1. Byte level: counts of the byte that followed each of the last 0..10
//    bytes, smoothed level by level with interpolated Kneser-Ney. Slots grow
//    with use: a context starts with room for a few next bytes and moves to
//    a wide slot when it meets more.
// 2. Chunks: the text is cut into chunks as it is read. A chunk ends where
//    the byte level is unsure what comes next (its most likely next byte has
//    under 80% probability): a place of real choice, such as the start of a
//    word or of the next word. Between two such places the text runs on
//    predictably, and that run is one chunk. The units are found by the
//    model itself, not by rules about letters or spaces.
// 3. Chunk graph: counts of the next byte after (the last k chunks, bytes of
//    the current chunk so far), for k = 1, 2, 3. These are the chunk-to-chunk
//    edges ("pages") seen one byte at a time: the counts after a partial
//    chunk are the summed counts of every edge to a chunk that starts with
//    those bytes, stored directly so a prediction is one lookup instead of a
//    walk over all edges. Each chunk level is smoothed onto the level below.
// A mixer blends the byte-level and chunk-level distributions with weights
// that follow their recent accuracy.
//
// A chunk is named by a hash of its bytes, not by an entry in a dictionary:
// an explicit chunk trie (grown LZ78-style from strings that kept returning)
// gave the same held-back score after 100 MB (1.7031 against 1.7032
// bits/byte) for more code and memory.
//
// Learning is counting only; with learning off nothing changes except the
// reading position.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "contest/designs/chunk_graph/context_table.h"
#include "contest/designs/chunk_graph/growing_context_table.h"
#include "contest/designs/chunk_graph/distribution_mixer.h"
#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/chunk_graph/kneser_ney.h"
#include "contest/designs/chunk_graph/table_fitting.h"
#include "contest/predictor.h"

namespace localmind::contest::chunk_graph {
namespace {

constexpr std::size_t kBitsPerByte = 8;

// One table per byte order (index = number of previous bytes in the
// context): narrow slots for every context, wide slots for the contexts
// that meet many different next bytes. Orders 0 to 2 have few contexts, so
// their narrow slots are already large, and the few contexts that meet more
// than 128 different bytes move to slots that hold all 256. Sizes keep the whole design near 1.9 GB peak, inside the 2 GB
// limit; the high orders fill up first, so they get the most slots.
constexpr std::array<GrowingTableSpec, 11> kByteOrderTables{{
    {1, 128, 1, 256},     // order 0
    {14, 128, 10, 256},   // order 1: far more slots than contexts, so none is ever pushed out
    {17, 128, 12, 256},   // order 2
    {19, 16, 15, 128},  // order 3
    {21, 12, 17, 96},   // order 4
    {22, 8, 18, 64},    // order 5
    {22, 6, 19, 48},    // order 6
    {23, 6, 19, 32},    // order 7
    {23, 6, 19, 32},    // order 8
    {22, 6, 17, 32},    // order 9
    {22, 6, 17, 32},    // order 10
}};
constexpr std::size_t kMaxByteOrder = kByteOrderTables.size() - 1;
// Orders 0 and 1 change rarely once learned (Kneser-Ney updates them only
// for new longer contexts), so their blend is kept per previous byte
// instead of being recomputed for every prediction.
constexpr std::size_t kFirstLookedUpOrder = 2;
constexpr std::size_t kByteValues = 256;
constexpr std::size_t kLowOrderRowCount = std::size_t{1} << (kBitsPerByte * (kFirstLookedUpOrder - 1));

// Chunk level k: (the last k chunks, current chunk so far).
constexpr std::array<GrowingTableSpec, 3> kChunkLevelTables{{
    {21, 8, 18, 64},  // 1 previous chunk
    {22, 6, 19, 32},  // 2 previous chunks
    {23, 6, 19, 32},  // 3 previous chunks
}};
constexpr std::size_t kChunkLevels = kChunkLevelTables.size();
// Part of the RAM limit the byte and chunk tables may take. The sizes above
// take about 0.91 of the 2 GB limit, so with the full limit they are kept;
// with less (as a member of the combined design) the largest are halved.
constexpr double kTableShareOfRamLimit = 0.92;
// A chunk ends before a byte whose most likely value has less than this
// probability at the byte level: there the text makes a real choice.
constexpr double kOpenChoiceProbability = 0.8;

// Discounts are re-estimated this often (in learned bytes); they move slowly.
constexpr std::uint64_t kDiscountRefreshBytes = 1 << 16;

// Mixer inputs: byte levels alone, then byte levels raised by chunk levels 1..k.
constexpr std::size_t kMixerInputs = 1 + kChunkLevels;
// Measured flat between 0.005 and 0.06.
constexpr double kMixerLearningRate = 0.02;
constexpr double kMixerMinimumWeight = 1e-4;
// How much the highest byte context found has seen (total count below
// each limit) tells the mixer how far to trust it.
constexpr std::array<double, 3> kConfidenceLimits{2.0, 4.0, 16.0};
constexpr std::size_t kConfidenceClasses = kConfidenceLimits.size() + 1;
// Weight sets: highest byte order found x its confidence x highest chunk level found.
constexpr std::size_t kMixerWeightSets = (kMaxByteOrder + 1) * kConfidenceClasses * (kChunkLevels + 1);

// Distinct seeds keep the hashes of different context kinds apart.
constexpr std::uint64_t kByteContextSeed = 0x6a09e667f3bcc908ULL;
constexpr std::uint64_t kChunkContextSeed = 0xbb67ae8584caa73bULL;

constexpr double kUniformProbability = 1.0 / 256.0;

// The highest byte order whose context was found (0 if none above the
// cached low orders) and the total count of that context.
struct ByteLevelsFound {
  std::size_t highest_order = 0;
  double highest_order_total = 0.0;
};

// One level of the chunk graph: its counts and the context it reads next.
struct ChunkLevel {
  explicit ChunkLevel(const GrowingTableSpec& spec) : table(spec) {}

  GrowingContextTable table;
  DiscountEstimator discounts;
  std::uint64_t hash = 0;
  std::size_t slot = GrowingContextTable::kNotFound;
  LevelSummary summary;
};

class ChunkGraph : public Predictor {
 public:
  explicit ChunkGraph(const DesignSettings& settings)
      : low_order_rows_(kLowOrderRowCount),
        low_order_row_is_current_(kLowOrderRowCount, 0),
        mixer_(kMixerInputs, kMixerWeightSets, kMixerLearningRate, kMixerMinimumWeight) {
    // Byte order tables first, then chunk level tables, fitted together.
    std::vector<GrowingTableSpec> specs(kByteOrderTables.begin(), kByteOrderTables.end());
    specs.insert(specs.end(), kChunkLevelTables.begin(), kChunkLevelTables.end());
    const auto table_budget =
        static_cast<std::size_t>(static_cast<double>(settings.ram_limit_bytes) * kTableShareOfRamLimit);
    const std::vector<GrowingTableSpec> fitted = fit_tables_to_budget(specs, table_budget);
    byte_tables_.reserve(kByteOrderTables.size());
    for (std::size_t order = 0; order < kByteOrderTables.size(); ++order) {
      byte_tables_.emplace_back(fitted[order]);
    }
    chunk_levels_.reserve(kChunkLevels);
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      chunk_levels_.emplace_back(fitted[kByteOrderTables.size() + level]);
    }
    locate_contexts();
  }

  // The mixer inputs are nested: input k = chunk level k's own share + its
  // lower share x input k-1, and input 0 is the byte levels. So their blend
  // is one scaled copy of the byte levels plus each chunk level's own share
  // with a combined weight, without building the inputs one by one.
  void predict(ByteProbabilities& probabilities) override {
    const ByteLevelsFound found = predict_byte_levels();
    weight_set_ = choose_weight_set(found);
    combine_mixer_weights();
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      probabilities[byte] = combined_weights_[0] * byte_level_[byte];
    }
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      const ChunkLevel& chunk_level = chunk_levels_[level];
      if (chunk_level.slot == GrowingContextTable::kNotFound) {
        continue;
      }
      add_own_share(chunk_level.table.view(chunk_level.slot), chunk_level.discounts, chunk_level.summary,
                    combined_weights_[level + 1], probabilities);
    }
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      learn_mixer(actual_byte);
      learn_byte_levels(actual_byte);
      learn_chunk_levels(actual_byte);
      refresh_discounts_now_and_then();
    }
    remember_byte(actual_byte);
    read_into_chunks(actual_byte);
    locate_contexts();
  }

  std::size_t learned_bytes() const override {
    std::size_t total = mixer_.memory_bytes();
    for (const GrowingContextTable& table : byte_tables_) {
      total += table.memory_bytes();
    }
    for (const ChunkLevel& level : chunk_levels_) {
      total += level.table.memory_bytes();
    }
    return total;
  }

 private:
  // Fills byte_level_. Works from the top level down, carrying the share
  // each level passes on, so the only 256-wide pass is the final one over
  // the low-order blend.
  ByteLevelsFound predict_byte_levels() {
    byte_level_.fill(0.0);
    ByteLevelsFound found;
    double share_from_above = 1.0;
    for (std::size_t order = kMaxByteOrder; order >= kFirstLookedUpOrder; --order) {
      if (byte_slots_[order] == GrowingContextTable::kNotFound) {
        continue;
      }
      const SlotView view = byte_tables_[order].view(byte_slots_[order]);
      const LevelSummary summary = summarize_level(view, byte_discounts_[order]);
      if (found.highest_order == 0) {
        found.highest_order = order;
        found.highest_order_total = summary.total;
      }
      add_own_share(view, byte_discounts_[order], summary, share_from_above, byte_level_);
      share_from_above *= summary.lower_share;
    }
    const ByteProbabilities& low_orders = low_order_row(recent_bytes_ & (kLowOrderRowCount - 1));
    double most_likely = 0.0;
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      byte_level_[byte] += share_from_above * low_orders[byte];
      most_likely = std::max(most_likely, byte_level_[byte]);
    }
    next_byte_is_open_choice_ = most_likely < kOpenChoiceProbability;
    return found;
  }

  // The blend of uniform and the orders below kFirstLookedUpOrder after the
  // given previous bytes, rebuilt only when learning changed one of them.
  const ByteProbabilities& low_order_row(std::uint64_t previous_bytes) {
    ByteProbabilities& row = low_order_rows_[previous_bytes];
    if (low_order_row_is_current_[previous_bytes] != 0) {
      return row;
    }
    row.fill(kUniformProbability);
    for (std::size_t order = 0; order < kFirstLookedUpOrder; ++order) {
      const std::size_t slot = byte_tables_[order].find(byte_context_hash(order, previous_bytes, 0));
      if (slot != GrowingContextTable::kNotFound) {
        raise_level(byte_tables_[order].view(slot), byte_discounts_[order], row);
      }
    }
    low_order_row_is_current_[previous_bytes] = 1;
    return row;
  }

  // combined_weights_[0] multiplies the byte levels, combined_weights_[k]
  // chunk level k's own share. Chunk level k's own share appears in every
  // input from k up, scaled by the lower shares of the levels in between.
  void combine_mixer_weights() {
    const double* weights = mixer_.weights(weight_set_);
    double carried = 0.0;
    for (std::size_t input = kMixerInputs; input-- > 1;) {
      const double lower_share_above = input < kChunkLevels ? chunk_levels_[input].summary.lower_share : 0.0;
      carried = weights[input] + lower_share_above * carried;
      combined_weights_[input] = carried;
    }
    combined_weights_[0] = weights[0] + chunk_levels_[0].summary.lower_share * carried;
  }

  void learn_mixer(std::uint8_t actual_byte) {
    std::array<double, kMixerInputs> input_probabilities{};
    input_probabilities[0] = byte_level_[actual_byte];
    double mixed = combined_weights_[0] * input_probabilities[0];
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      const ChunkLevel& chunk_level = chunk_levels_[level];
      double own_share = 0.0;
      if (chunk_level.slot != GrowingContextTable::kNotFound) {
        own_share = own_share_of(chunk_level.table.view(chunk_level.slot), chunk_level.discounts,
                                 chunk_level.summary, actual_byte);
      }
      input_probabilities[level + 1] = own_share + chunk_level.summary.lower_share * input_probabilities[level];
      mixed += combined_weights_[level + 1] * own_share;
    }
    mixer_.learn(weight_set_, input_probabilities.data(), mixed);
  }

  // Kneser-Ney's lower levels count in how many different longer contexts a
  // byte followed, not how often. Updating a lower level only when the byte
  // was new at the level above gives exactly those counts.
  void learn_byte_levels(std::uint8_t actual_byte) {
    for (std::size_t order = kMaxByteOrder + 1; order-- > 0;) {
      GrowingContextTable& table = byte_tables_[order];
      const std::uint64_t hash = byte_context_hash(order, recent_bytes_, older_bytes_);
      const std::size_t slot = table.find_or_create(hash);
      if (slot == GrowingContextTable::kNotFound) {
        continue;
      }
      const std::uint32_t count_before = table.add(slot, hash, actual_byte);
      byte_discounts_[order].record(count_before);
      if (order < kFirstLookedUpOrder) {
        forget_low_order_rows(order);
      }
      if (count_before > 0) {
        return;
      }
    }
  }

  // A change at `changed_order` touches every row whose last changed_order
  // bytes are the current ones.
  void forget_low_order_rows(std::size_t changed_order) {
    const std::size_t shared_bits = kBitsPerByte * changed_order;
    const std::uint64_t shared_bytes = recent_bytes_ & ((std::uint64_t{1} << shared_bits) - 1);
    const std::uint64_t older_byte_patterns = kLowOrderRowCount >> shared_bits;
    for (std::uint64_t older_bytes = 0; older_bytes < older_byte_patterns; ++older_bytes) {
      low_order_row_is_current_[(older_bytes << shared_bits) | shared_bytes] = 0;
    }
  }

  // The same rule between the chunk levels, from the longest context down;
  // the chunk levels sit above the byte levels and do not change them.
  void learn_chunk_levels(std::uint8_t actual_byte) {
    for (std::size_t level = kChunkLevels; level-- > 0;) {
      ChunkLevel& chunk_level = chunk_levels_[level];
      const std::size_t slot = chunk_level.table.find_or_create(chunk_level.hash);
      if (slot == GrowingContextTable::kNotFound) {
        continue;
      }
      const std::uint32_t count_before = chunk_level.table.add(slot, chunk_level.hash, actual_byte);
      chunk_level.discounts.record(count_before);
      if (count_before > 0) {
        return;
      }
    }
  }

  void refresh_discounts_now_and_then() {
    ++learned_byte_count_;
    if (learned_byte_count_ % kDiscountRefreshBytes != 0) {
      return;
    }
    for (DiscountEstimator& discounts : byte_discounts_) {
      discounts.refresh();
    }
    for (ChunkLevel& level : chunk_levels_) {
      level.discounts.refresh();
    }
    std::fill(low_order_row_is_current_.begin(), low_order_row_is_current_.end(), 0);
  }

  void remember_byte(std::uint8_t actual_byte) {
    constexpr std::size_t kNewestOlderByteShift = 56;
    older_bytes_ = (older_bytes_ << kBitsPerByte) | (recent_bytes_ >> kNewestOlderByteShift);
    recent_bytes_ = (recent_bytes_ << kBitsPerByte) | actual_byte;
  }

  // The current chunk runs on through predictable bytes; an open choice
  // finishes it and the byte starts the next one.
  void read_into_chunks(std::uint8_t actual_byte) {
    if (!next_byte_is_open_choice_) {
      current_chunk_ = combine_hash(current_chunk_, actual_byte);
      return;
    }
    for (std::size_t index = kChunkLevels - 1; index > 0; --index) {
      recent_chunks_[index] = recent_chunks_[index - 1];
    }
    recent_chunks_[0] = current_chunk_;
    current_chunk_ = combine_hash(kChunkContextSeed, actual_byte);
  }

  // Finds every context the next prediction reads. All lookups are started
  // before any is waited for, so their memory loads overlap.
  void locate_contexts() {
    std::array<std::uint64_t, kMaxByteOrder + 1> byte_hashes{};
    for (std::size_t order = kFirstLookedUpOrder; order <= kMaxByteOrder; ++order) {
      byte_hashes[order] = byte_context_hash(order, recent_bytes_, older_bytes_);
      byte_tables_[order].prefetch(byte_hashes[order]);
    }
    // Level k's context is the current chunk so far and the last k chunks.
    std::uint64_t chunk_hash = combine_hash(kChunkContextSeed, current_chunk_);
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      chunk_hash = combine_hash(chunk_hash, recent_chunks_[level]);
      chunk_levels_[level].hash = chunk_hash;
      chunk_levels_[level].table.prefetch(chunk_hash);
    }
    for (std::size_t order = kFirstLookedUpOrder; order <= kMaxByteOrder; ++order) {
      byte_slots_[order] = byte_tables_[order].find(byte_hashes[order]);
    }
    for (ChunkLevel& level : chunk_levels_) {
      level.slot = level.table.find(level.hash);
      level.summary = LevelSummary{};
      if (level.slot != GrowingContextTable::kNotFound) {
        level.summary = summarize_level(level.table.view(level.slot), level.discounts);
      }
    }
  }

  // recent_bytes holds the last 8 bytes (most recent lowest), older_bytes the 8 before.
  static std::uint64_t byte_context_hash(std::size_t order, std::uint64_t recent_bytes, std::uint64_t older_bytes) {
    constexpr std::size_t kBytesPerWord = sizeof(recent_bytes);
    if (order < kBytesPerWord) {
      const std::uint64_t context = recent_bytes & ((std::uint64_t{1} << (kBitsPerByte * order)) - 1);
      return combine_hash(kByteContextSeed + order, context);
    }
    std::uint64_t older_context = older_bytes;
    if (order - kBytesPerWord < kBytesPerWord) {
      older_context &= (std::uint64_t{1} << (kBitsPerByte * (order - kBytesPerWord))) - 1;
    }
    return combine_hash(combine_hash(kByteContextSeed + order, recent_bytes), older_context);
  }

  std::size_t choose_weight_set(const ByteLevelsFound& found) const {
    std::size_t confidence = 0;
    while (confidence < kConfidenceLimits.size() && found.highest_order_total >= kConfidenceLimits[confidence]) {
      ++confidence;
    }
    std::size_t highest_chunk_level_found = 0;
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      if (chunk_levels_[level].slot != GrowingContextTable::kNotFound) {
        highest_chunk_level_found = level + 1;
      }
    }
    const std::size_t byte_situation = found.highest_order * kConfidenceClasses + confidence;
    return byte_situation * (kChunkLevels + 1) + highest_chunk_level_found;
  }

  std::vector<GrowingContextTable> byte_tables_;
  std::array<DiscountEstimator, kMaxByteOrder + 1> byte_discounts_{};
  std::array<std::size_t, kMaxByteOrder + 1> byte_slots_{};
  std::uint64_t recent_bytes_ = 0;
  std::uint64_t older_bytes_ = 0;
  std::vector<ByteProbabilities> low_order_rows_;
  std::vector<std::uint8_t> low_order_row_is_current_;
  ByteProbabilities byte_level_{};
  bool next_byte_is_open_choice_ = false;

  // Chunks are named by a hash of their bytes.
  std::uint64_t current_chunk_ = 0;
  // Most recent first.
  std::array<std::uint64_t, kChunkLevels> recent_chunks_{};
  std::vector<ChunkLevel> chunk_levels_;

  DistributionMixer mixer_;
  std::size_t weight_set_ = 0;
  std::array<double, kMixerInputs> combined_weights_{};
  std::uint64_t learned_byte_count_ = 0;
};

}  // namespace

LM_REGISTER_DESIGN(chunk_graph, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<ChunkGraph>(settings);
});

}  // namespace localmind::contest::chunk_graph
