// Design "ssd_walker": chunk_graph's smoothed byte contexts, with the long
// contexts in a two-tier page store that grows onto the SSD.
//
// 1. Byte orders 0 to 6 live in RAM tables, as in chunk_graph.
// 2. Longer contexts live in the two-tier store, each under an anchor:
//    - byte orders 7 to 10 (chunk_graph's high orders): the anchor is the
//      whole context, so one group is one context, looked up every byte;
//    - chunk levels: the text is cut into chunks where the byte levels are
//      unsure what comes next (as chunk_graph does), and a context is (the
//      last k chunks, the current chunk's bytes so far). The anchor, the
//      last k chunks, is fixed for the whole chunk, so all its contexts are
//      stored together and one SSD read when the chunk starts serves every
//      byte of the chunk.
// 3. Anchored contexts live in a hot table in RAM. When it fills, the least
//    recently used are spilled in one sorted batch to the cold store: sorted
//    runs on the SSD, merged in tiers (cold_store.h). When an anchor that
//    is not wholly in RAM comes up, its group is read back from the SSD.
// All levels are smoothed with interpolated Kneser-Ney into one chain, and
// an exponentiated-gradient mixer blends the cut points of the chain, with
// a weight set per situation (chunk_graph's mixer, with page_walker's split
// by the kind of the last byte).
//
// Learning is counting only. With learning off nothing learned changes:
// records still move between RAM and the SSD, but they keep their counts.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "contest/designs/chunk_graph/distribution_mixer.h"
#include "contest/designs/chunk_graph/growing_context_table.h"
#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/chunk_graph/kneser_ney.h"
#include "contest/designs/ssd_walker/cold_store.h"
#include "contest/designs/ssd_walker/hot_table.h"
#include "contest/designs/ssd_walker/tuning.h"
#include "contest/predictor.h"

namespace localmind::contest::ssd_walker {
namespace {

using chunk_graph::combine_hash;
using chunk_graph::DiscountEstimator;
using chunk_graph::GrowingContextTable;
using chunk_graph::LevelSummary;

constexpr std::size_t kBitsPerByte = 8;
// Shifts the newest byte of a 64-bit history word to the top.
constexpr std::size_t kNewestOlderByteShift = 56;
constexpr std::size_t kByteValues = 256;
constexpr double kUniformProbability = 1.0 / 256.0;
constexpr std::size_t kRamOrders = kRamOrderTables.size();
constexpr std::size_t kMaxRamOrder = kRamOrders - 1;

constexpr std::size_t count_anchored_levels(AnchorKind kind) {
  std::size_t count = 0;
  for (const AnchoredLevelSpec& spec : kAnchoredLevels) {
    if (spec.kind == kind) {
      ++count;
    }
  }
  return count;
}

constexpr std::size_t kChunkLevels = count_anchored_levels(AnchorKind::kChunksBeforeChunk);
// Levels of the byte chain above the RAM orders: every level not chunk-anchored.
constexpr std::size_t kStoredByteLevels = kAnchoredLevels.size() - kChunkLevels;

constexpr bool stored_byte_levels_come_first() {
  for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
    if ((kAnchoredLevels[index].kind != AnchorKind::kChunksBeforeChunk) != (index < kStoredByteLevels)) {
      return false;
    }
  }
  return true;
}
static_assert(stored_byte_levels_come_first(), "stored byte levels extend the byte chain, so they come first");


constexpr std::size_t kMaxAnchorBytes = 15;
constexpr std::size_t kMaxAnchorChunks = 8;

constexpr bool anchors_fit_the_history() {
  for (const AnchoredLevelSpec& spec : kAnchoredLevels) {
    const bool is_bytes = spec.kind == AnchorKind::kLastBytes;
    if (is_bytes && spec.length > kMaxAnchorBytes) {
      return false;
    }
    if (!is_bytes && spec.length > kMaxAnchorChunks) {
      return false;
    }
  }
  return true;
}
static_assert(anchors_fit_the_history(), "anchors reach back at most 15 bytes or 8 chunks");

// A level's rank is the number of shorter levels of its kind before it; its
// shorter level is the one just before it of the same kind.
constexpr std::array<std::size_t, kAnchoredLevels.size()> level_ranks() {
  std::array<std::size_t, kAnchoredLevels.size()> ranks{};
  for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
    for (std::size_t earlier = 0; earlier < index; ++earlier) {
      if (kAnchoredLevels[earlier].kind == kAnchoredLevels[index].kind) {
        ++ranks[index];
      }
    }
  }
  return ranks;
}

constexpr std::array<std::size_t, kAnchoredLevels.size()> shorter_levels() {
  std::array<std::size_t, kAnchoredLevels.size()> shorter{};
  for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
    for (std::size_t earlier = 0; earlier < index; ++earlier) {
      if (kAnchoredLevels[earlier].kind == kAnchoredLevels[index].kind) {
        shorter[index] = earlier;
      }
    }
  }
  return shorter;
}

constexpr std::array<std::size_t, kAnchoredLevels.size()> kLevelRanks = level_ranks();
constexpr std::array<std::size_t, kAnchoredLevels.size()> kShorterLevels = shorter_levels();
constexpr std::size_t kLoadRounds = kAnchoredLevels.size();

// Byte chain: RAM orders, then the byte orders in the store.
constexpr std::size_t kByteChainLevels = kRamOrders + kStoredByteLevels;
// Mixer inputs: the byte chain alone, then raised by each chunk-anchored level in turn.
constexpr std::size_t kMixerInputs = 1 + kChunkLevels;
constexpr std::size_t kConfidenceClasses = kConfidenceLimits.size() + 1;
constexpr std::size_t kMixerWeightSets =
    kByteChainLevels * kConfidenceClasses * (kChunkLevels + 1) * kByteKinds;

constexpr std::uint64_t kByteContextSeed = 0x6a09e667f3bcc908ULL;
constexpr std::uint64_t kChunkSeed = 0xbb67ae8584caa73bULL;
constexpr std::uint64_t kAnchorSeed = 0x3c6ef372fe94f82bULL;

struct AnchoredLevel {
  AnchoredLevelSpec spec{};
  DiscountEstimator discounts;
  std::uint64_t anchor = 0;
  std::uint32_t suffix_check = 0;
  HotRecord* record = nullptr;
  LevelSummary summary;
};

// What the byte chain found for the weight set: its highest level with a
// context and how much that context has seen.
struct ByteChainFound {
  std::size_t highest_level = 0;
  double highest_level_total = 0.0;
};

struct IoSnapshot {
  std::uint64_t text_bytes = 0;
  ColdStoreCounters counters;
  std::uint64_t device_read_bytes = 0;
  std::uint64_t device_write_bytes = 0;
  double wall_seconds = 0.0;
};

std::size_t byte_kind(std::uint8_t byte);
std::uint64_t read_process_io_value(const std::string& name);

class SsdWalker : public Predictor {
 public:
  explicit SsdWalker(const DesignSettings& settings)
      : hot_(kHotTableBytes, kHotWideBytes),
        cold_(settings.work_folder, kColdStoreBytes),
        hot_anchors_(std::size_t{1} << kHotAnchorSlotsLog2, 0),
        mixer_(kMixerInputs, kMixerWeightSets, kMixerLearningRate, kMixerMinimumWeight),
        start_time_(std::chrono::steady_clock::now()) {
    ram_tables_.reserve(kRamOrders);
    for (const chunk_graph::GrowingTableSpec& spec : kRamOrderTables) {
      ram_tables_.emplace_back(spec);
    }
    for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
      anchored_levels_[index].spec = kAnchoredLevels[index];
    }
    move_anchors(true);
    locate_contexts();
  }

  SsdWalker(const SsdWalker&) = delete;
  SsdWalker& operator=(const SsdWalker&) = delete;

  ~SsdWalker() override {
    const IoSnapshot end = take_snapshot();
    report_phase("learning", IoSnapshot{}, training_end_);
    report_phase("held-back", training_end_, end);
    std::fprintf(stderr,
                 "ssd_walker: store %.2f GB in %zu runs (limit %.1f GB) | hot records %zu of %zu, %llu refused | "
                 "run indexes and filters %.1f MB | spills %llu merges %llu prunes %llu\n",
                 static_cast<double>(cold_.stored_bytes()) / 1e9, cold_.run_count(),
                 static_cast<double>(kColdStoreBytes) / 1e9, hot_.occupied(), hot_.capacity(),
                 static_cast<unsigned long long>(hot_.refused_insertions()),
                 static_cast<double>(cold_.memory_bytes()) / 1e6,
                 static_cast<unsigned long long>(end.counters.spills),
                 static_cast<unsigned long long>(end.counters.merges),
                 static_cast<unsigned long long>(end.counters.prunes));
  }

  void predict(ByteProbabilities& probabilities) override {
    const ByteChainFound found = predict_byte_chain();
    weight_set_ = choose_weight_set(found);
    combine_mixer_weights();
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      probabilities[byte] = combined_weights_[0] * byte_chain_[byte];
    }
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      const AnchoredLevel& chunk_level = anchored_levels_[kStoredByteLevels + level];
      if (chunk_level.record == nullptr) {
        continue;
      }
      chunk_graph::add_own_share(hot_.view(*chunk_level.record), chunk_level.discounts, chunk_level.summary,
                                 combined_weights_[level + 1], probabilities);
    }
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    learning_ = learning;
    if (learning) {
      learn_mixer(actual_byte);
      learn_byte_chain(actual_byte);
      learn_chunk_levels(actual_byte);
      refresh_discounts_now_and_then();
    } else if (!learning_ended_) {
      learning_ended_ = true;
      training_end_ = take_snapshot();
    }
    ++text_bytes_;
    remember_byte(actual_byte);
    read_into_chunks(actual_byte);
    locate_contexts();
  }

  std::size_t learned_bytes() const override {
    std::size_t total = mixer_.memory_bytes() + hot_.memory_bytes() + cold_.stored_bytes();
    for (const GrowingContextTable& table : ram_tables_) {
      total += table.memory_bytes();
    }
    return total;
  }

 private:
  // Fills byte_chain_ from the highest byte level down, carrying the share
  // each level passes on.
  ByteChainFound predict_byte_chain() {
    byte_chain_.fill(0.0);
    ByteChainFound found;
    bool any_found = false;
    double share_from_above = 1.0;
    for (std::size_t level = kStoredByteLevels; level-- > 0;) {
      const AnchoredLevel& anchored = anchored_levels_[level];
      if (anchored.record == nullptr) {
        continue;
      }
      if (!any_found) {
        any_found = true;
        found.highest_level = kRamOrders + level;
        found.highest_level_total = anchored.summary.total;
      }
      chunk_graph::add_own_share(hot_.view(*anchored.record), anchored.discounts, anchored.summary, share_from_above,
                                 byte_chain_);
      share_from_above *= anchored.summary.lower_share;
    }
    for (std::size_t order = kRamOrders; order-- > 0;) {
      if (ram_slots_[order] == GrowingContextTable::kNotFound) {
        continue;
      }
      const chunk_graph::SlotView view = ram_tables_[order].view(ram_slots_[order]);
      const LevelSummary summary = chunk_graph::summarize_level(view, ram_discounts_[order]);
      if (!any_found) {
        any_found = true;
        found.highest_level = order;
        found.highest_level_total = summary.total;
      }
      chunk_graph::add_own_share(view, ram_discounts_[order], summary, share_from_above, byte_chain_);
      share_from_above *= summary.lower_share;
    }
    double most_likely = 0.0;
    for (std::size_t byte = 0; byte < kByteValues; ++byte) {
      byte_chain_[byte] += share_from_above * kUniformProbability;
      most_likely = std::max(most_likely, byte_chain_[byte]);
    }
    next_byte_is_open_choice_ = most_likely < kOpenChoiceProbability;
    return found;
  }

  // As in chunk_graph: chunk level k's own share appears in every mixer
  // input from k up, scaled by the lower shares of the levels in between.
  void combine_mixer_weights() {
    const double* weights = mixer_.weights(weight_set_);
    double carried = 0.0;
    for (std::size_t input = kMixerInputs; input-- > 1;) {
      double lower_share_above = 0.0;
      if (input < kChunkLevels) {
        lower_share_above = anchored_levels_[kStoredByteLevels + input].summary.lower_share;
      }
      carried = weights[input] + lower_share_above * carried;
      combined_weights_[input] = carried;
    }
    combined_weights_[0] = weights[0] + anchored_levels_[kStoredByteLevels].summary.lower_share * carried;
  }

  void learn_mixer(std::uint8_t actual_byte) {
    std::array<double, kMixerInputs> input_probabilities{};
    input_probabilities[0] = byte_chain_[actual_byte];
    double mixed = combined_weights_[0] * input_probabilities[0];
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      const AnchoredLevel& chunk_level = anchored_levels_[kStoredByteLevels + level];
      double own_share = 0.0;
      if (chunk_level.record != nullptr) {
        own_share = chunk_graph::own_share_of(hot_.view(*chunk_level.record), chunk_level.discounts,
                                              chunk_level.summary, actual_byte);
      }
      input_probabilities[level + 1] = own_share + chunk_level.summary.lower_share * input_probabilities[level];
      mixed += combined_weights_[level + 1] * own_share;
    }
    mixer_.learn(weight_set_, input_probabilities.data(), mixed);
  }

  // Kneser-Ney: a lower level counts a byte only when it was new at the
  // level above, from the longest byte context down to order 0.
  void learn_byte_chain(std::uint8_t actual_byte) {
    for (std::size_t level = kStoredByteLevels; level-- > 0;) {
      if (learn_anchored_level(anchored_levels_[level], actual_byte)) {
        return;
      }
    }
    for (std::size_t order = kRamOrders; order-- > 0;) {
      GrowingContextTable& table = ram_tables_[order];
      const std::uint64_t hash = byte_context_hash(order, recent_bytes_, older_bytes_);
      const std::size_t slot = table.find_or_create(hash);
      if (slot == GrowingContextTable::kNotFound) {
        continue;
      }
      const std::uint32_t count_before = table.add(slot, hash, actual_byte);
      ram_discounts_[order].record(count_before);
      if (count_before > 0) {
        return;
      }
    }
  }

  // The same rule among the chunk-anchored levels; they sit above the byte
  // chain and do not change it.
  void learn_chunk_levels(std::uint8_t actual_byte) {
    for (std::size_t level = kAnchoredLevels.size(); level-- > kStoredByteLevels;) {
      if (learn_anchored_level(anchored_levels_[level], actual_byte)) {
        return;
      }
    }
  }

  // Returns true when the byte had been seen in this context before.
  bool learn_anchored_level(AnchoredLevel& level, std::uint8_t actual_byte) {
    HotRecord* record = hot_.find_or_create(level.anchor, level.suffix_check);
    if (record == nullptr) {
      return false;
    }
    record->last_used_epoch = current_epoch();
    const std::uint32_t count_before = hot_.add(*record, actual_byte);
    level.discounts.record(count_before);
    return count_before > 0;
  }

  void refresh_discounts_now_and_then() {
    ++learned_byte_count_;
    if (learned_byte_count_ % kDiscountRefreshBytes != 0) {
      return;
    }
    for (DiscountEstimator& discounts : ram_discounts_) {
      discounts.refresh();
    }
    for (AnchoredLevel& level : anchored_levels_) {
      level.discounts.refresh();
    }
  }

  void remember_byte(std::uint8_t actual_byte) {
    older_bytes_ = (older_bytes_ << kBitsPerByte) | (recent_bytes_ >> kNewestOlderByteShift);
    recent_bytes_ = (recent_bytes_ << kBitsPerByte) | actual_byte;
  }

  // The current chunk runs on through predictable bytes; an open choice
  // finishes it and the byte starts the next one. Then the anchors move on.
  void read_into_chunks(std::uint8_t actual_byte) {
    const bool chunk_starts = next_byte_is_open_choice_;
    if (chunk_starts) {
      for (std::size_t index = kMaxAnchorChunks - 1; index > 0; --index) {
        recent_chunks_[index] = recent_chunks_[index - 1];
      }
      recent_chunks_[0] = current_chunk_;
      current_chunk_ = combine_hash(kChunkSeed, actual_byte);
    } else {
      current_chunk_ = combine_hash(current_chunk_, actual_byte);
    }
    move_anchors(chunk_starts);
  }

  // Last-bytes anchors move on every byte, the others when a chunk starts;
  // every level's context moves on every byte. Then the groups the next
  // prediction needs are read from the SSD.
  void move_anchors(bool chunk_starts) {
    for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
      AnchoredLevel& level = anchored_levels_[index];
      // A last-bytes anchor is the whole context.
      std::uint64_t suffix = current_chunk_;
      std::uint64_t content = 0;
      if (level.spec.kind == AnchorKind::kLastBytes) {
        suffix = 0;
        content = byte_context_hash(level.spec.length, recent_bytes_, older_bytes_);
      } else {
        content = kChunkSeed;
        for (std::size_t chunk = 0; chunk < level.spec.length; ++chunk) {
          content = combine_hash(content, recent_chunks_[chunk]);
        }
      }
      const bool anchor_moves = chunk_starts || level.spec.kind == AnchorKind::kLastBytes;
      if (anchor_moves) {
        level.anchor = combine_hash(kAnchorSeed + index + 1, content) | 1;
      }
      level.suffix_check = static_cast<std::uint32_t>(combine_hash(level.anchor, suffix) >> 32);
    }
    load_cold_anchors();
  }

  // Reads, in rounds, the groups of anchors not wholly in RAM. A level's
  // group is read only when the next shorter level of its kind has the
  // current context: a context never seen cannot have been seen with more
  // before it. Most long contexts are new, so this saves most reads. The
  // reads of one round go to the SSD together.
  void load_cold_anchors() {
    if (!cold_.enabled()) {
      return;
    }
    for (std::size_t round = 0; round < kLoadRounds; ++round) {
      anchors_to_load_.clear();
      for (std::size_t index = 0; index < kAnchoredLevels.size(); ++index) {
        if (kLevelRanks[index] != round || !shorter_level_has_context(index)) {
          continue;
        }
        const std::uint64_t anchor = anchored_levels_[index].anchor;
        if (hot_anchors_[hot_anchor_slot(anchor)] != anchor) {
          anchors_to_load_.push_back(anchor);
        }
      }
      if (anchors_to_load_.empty()) {
        continue;
      }
      const std::uint16_t epoch = current_epoch();
      cold_.load(anchors_to_load_, [this, epoch](const StoredRecord& record) { hot_.insert_loaded(record, epoch); });
      for (const std::uint64_t anchor : anchors_to_load_) {
        hot_anchors_[hot_anchor_slot(anchor)] = anchor;
      }
    }
  }

  bool shorter_level_has_context(std::size_t index) {
    if (kLevelRanks[index] == 0) {
      return true;
    }
    const AnchoredLevel& shorter = anchored_levels_[kShorterLevels[index]];
    return hot_.find(shorter.anchor, shorter.suffix_check) != nullptr;
  }

  // Finds every context the next prediction reads. Spilling first means
  // the records found stay in place until the next byte.
  void locate_contexts() {
    if (hot_.needs_spill(kSpillAtFill)) {
      spill();
    }
    for (const AnchoredLevel& level : anchored_levels_) {
      hot_.prefetch(level.anchor, level.suffix_check);
    }
    std::array<std::uint64_t, kRamOrders> hashes{};
    for (std::size_t order = 0; order < kRamOrders; ++order) {
      hashes[order] = byte_context_hash(order, recent_bytes_, older_bytes_);
      ram_tables_[order].prefetch(hashes[order]);
    }
    for (std::size_t order = 0; order < kRamOrders; ++order) {
      ram_slots_[order] = ram_tables_[order].find(hashes[order]);
    }
    for (AnchoredLevel& level : anchored_levels_) {
      level.record = hot_.find(level.anchor, level.suffix_check);
      level.summary = LevelSummary{};
      if (level.record == nullptr) {
        continue;
      }
      level.record->last_used_epoch = current_epoch();
      level.summary = chunk_graph::summarize_level(hot_.view(*level.record), level.discounts);
    }
  }

  // Moves the least recently used records out of RAM, the changed ones to
  // the SSD when the cold store is on. Their anchors are no longer wholly in
  // RAM, so they will be read again when they next come up; the current
  // anchors are read again at once.
  void spill() {
    const auto wanted = static_cast<std::size_t>(kSpillShare * static_cast<double>(hot_.capacity()));
    const std::vector<std::size_t> positions = hot_.least_recently_used(current_epoch(), wanted);
    if (cold_.enabled()) {
      cold_.add_spilled(hot_, positions, learning_);
    }
    for (const std::size_t position : positions) {
      const std::uint64_t anchor = hot_.record_at(position).anchor;
      std::uint64_t& slot = hot_anchors_[hot_anchor_slot(anchor)];
      if (slot == anchor) {
        slot = 0;
      }
      hot_.remove(position);
    }
    load_cold_anchors();
  }

  std::size_t choose_weight_set(const ByteChainFound& found) const {
    std::size_t confidence = 0;
    while (confidence < kConfidenceLimits.size() && found.highest_level_total >= kConfidenceLimits[confidence]) {
      ++confidence;
    }
    std::size_t highest_chunk_level_found = 0;
    for (std::size_t level = 0; level < kChunkLevels; ++level) {
      if (anchored_levels_[kStoredByteLevels + level].record != nullptr) {
        highest_chunk_level_found = level + 1;
      }
    }
    std::size_t kind = 0;
    if (kWeightsByByteKind) {
      kind = byte_kind(static_cast<std::uint8_t>(recent_bytes_ & 0xFF));
    }
    const std::size_t byte_situation = found.highest_level * kConfidenceClasses + confidence;
    const std::size_t chunk_situation = byte_situation * (kChunkLevels + 1) + highest_chunk_level_found;
    return chunk_situation * kByteKinds + kind;
  }

  std::uint16_t current_epoch() const { return static_cast<std::uint16_t>(text_bytes_ / kBytesPerEpoch); }

  static std::size_t hot_anchor_slot(std::uint64_t anchor) {
    return static_cast<std::size_t>(anchor >> (64 - kHotAnchorSlotsLog2));
  }

  // recent_bytes holds the last 8 bytes (most recent lowest), older_bytes the 8 before.
  static std::uint64_t byte_context_hash(std::size_t order, std::uint64_t recent_bytes, std::uint64_t older_bytes) {
    constexpr std::size_t kBytesPerWord = sizeof(recent_bytes);
    static_assert(kMaxAnchorBytes < 2 * kBytesPerWord, "the byte history holds 16 bytes");
    if (order < kBytesPerWord) {
      const std::uint64_t context = recent_bytes & ((std::uint64_t{1} << (kBitsPerByte * order)) - 1);
      return combine_hash(kByteContextSeed + order, context);
    }
    const std::uint64_t older_context =
        older_bytes & ((std::uint64_t{1} << (kBitsPerByte * (order - kBytesPerWord))) - 1);
    return combine_hash(combine_hash(kByteContextSeed + order, recent_bytes), older_context);
  }

  IoSnapshot take_snapshot() const {
    IoSnapshot snapshot;
    snapshot.text_bytes = text_bytes_;
    snapshot.counters = cold_.counters();
    snapshot.device_read_bytes = read_process_io_value("read_bytes");
    snapshot.device_write_bytes = read_process_io_value("write_bytes");
    snapshot.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
    return snapshot;
  }

  static void report_phase(const char* phase, const IoSnapshot& start, const IoSnapshot& end) {
    const auto text = static_cast<double>(std::max<std::uint64_t>(1, end.text_bytes - start.text_bytes));
    const ColdStoreCounters& before = start.counters;
    const ColdStoreCounters& after = end.counters;
    std::fprintf(stderr,
                 "ssd_walker %s: %.1f MB text in %.0f s wall | per text byte: %.3f group reads, %.1f B random read, "
                 "%.1f B merge read, %.1f B written | device (incl. text file) read %.2f GB, written %.2f GB\n",
                 phase, text / 1e6, end.wall_seconds - start.wall_seconds,
                 static_cast<double>(after.group_reads - before.group_reads) / text,
                 static_cast<double>(after.random_bytes_read - before.random_bytes_read) / text,
                 static_cast<double>(after.merge_bytes_read - before.merge_bytes_read) / text,
                 static_cast<double>(after.bytes_written - before.bytes_written) / text,
                 static_cast<double>(end.device_read_bytes - start.device_read_bytes) / 1e9,
                 static_cast<double>(end.device_write_bytes - start.device_write_bytes) / 1e9);
  }

  std::vector<GrowingContextTable> ram_tables_;
  std::array<DiscountEstimator, kRamOrders> ram_discounts_{};
  std::array<std::size_t, kRamOrders> ram_slots_{};
  std::array<AnchoredLevel, kAnchoredLevels.size()> anchored_levels_{};

  HotTable hot_;
  ColdStore cold_;
  // Anchors whose stored groups are wholly in RAM, one per slot; a slot
  // taken over by another anchor only costs a read later.
  std::vector<std::uint64_t> hot_anchors_;
  std::vector<std::uint64_t> anchors_to_load_;

  std::uint64_t recent_bytes_ = 0;
  std::uint64_t older_bytes_ = 0;
  std::uint64_t current_chunk_ = 0;
  // Most recent first.
  std::array<std::uint64_t, kMaxAnchorChunks> recent_chunks_{};
  ByteProbabilities byte_chain_{};
  bool next_byte_is_open_choice_ = false;

  chunk_graph::DistributionMixer mixer_;
  std::size_t weight_set_ = 0;
  std::array<double, kMixerInputs> combined_weights_{};
  std::uint64_t learned_byte_count_ = 0;
  std::uint64_t text_bytes_ = 0;

  std::chrono::steady_clock::time_point start_time_;
  bool learning_ended_ = false;
  // Pruning the cold store drops learned contexts, so it waits while learning is off.
  bool learning_ = true;
  IoSnapshot training_end_;
};

// Letters, capitals, digits, spaces, other printable bytes, and the rest.
std::size_t byte_kind(std::uint8_t byte) {
  if (byte >= 'a' && byte <= 'z') {
    return 0;
  }
  if (byte >= 'A' && byte <= 'Z') {
    return 1;
  }
  if (byte >= '0' && byte <= '9') {
    return 2;
  }
  if (byte == ' ') {
    return 3;
  }
  if (byte > ' ' && byte < 0x7F) {
    return 4;
  }
  return 5;
}

// A counter from /proc/self/io: bytes this process made the storage devices
// read or write (page-cache hits are not counted).
std::uint64_t read_process_io_value(const std::string& name) {
  std::ifstream file("/proc/self/io");
  std::string key;
  std::uint64_t value = 0;
  while (file >> key >> value) {
    if (key == name + ":") {
      return value;
    }
  }
  return 0;
}

}  // namespace

LM_REGISTER_DESIGN(ssd_walker, [](const DesignSettings& settings) -> std::unique_ptr<Predictor> {
  return std::make_unique<SsdWalker>(settings);
});

}  // namespace localmind::contest::ssd_walker
