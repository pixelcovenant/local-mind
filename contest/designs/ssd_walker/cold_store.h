#pragma once

// The cold tier: context groups in sorted runs on the SSD, merged in tiers
// like a log-structured merge tree. Every write is a long sequential stream
// (a spill from RAM or a merge); every read is one group, a few pages, found
// through the run's page anchors and Bloom filter kept in RAM. When the runs
// together grow past the store's size, all of them are merged into one and
// the least-seen contexts are dropped.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/ssd_walker/hot_table.h"
#include "contest/designs/ssd_walker/run_file.h"
#include "contest/designs/ssd_walker/tuning.h"

namespace localmind::contest::ssd_walker {

struct ColdStoreCounters {
  std::uint64_t anchor_loads = 0;
  std::uint64_t group_reads = 0;
  std::uint64_t random_bytes_read = 0;
  std::uint64_t merge_bytes_read = 0;
  std::uint64_t bytes_written = 0;
  std::uint64_t spills = 0;
  std::uint64_t merges = 0;
  std::uint64_t prunes = 0;
};

class ColdStore {
 public:
  ColdStore(std::string folder, std::uint64_t capacity_bytes)
      : folder_(std::move(folder)), capacity_bytes_(capacity_bytes) {}

  ColdStore(const ColdStore&) = delete;
  ColdStore& operator=(const ColdStore&) = delete;

  ~ColdStore() {
    for (const RunInfo& run : runs_) {
      ::close(run.file);
    }
  }

  bool enabled() const { return capacity_bytes_ > 0; }

  // Writes the changed records among `positions` as a new run, then merges
  // runs as the tiers fill. When the store is over its size and pruning is
  // allowed (it drops learned contexts, so not while learning is off), all
  // runs are merged into one and the least-seen contexts are dropped, except
  // those still in RAM: an unchanged record in RAM relies on its SSD copy.
  void add_spilled(const HotTable& table, std::vector<std::size_t> positions, bool pruning_allowed) {
    ++counters_.spills;
    std::sort(positions.begin(), positions.end(), [&table](std::size_t left, std::size_t right) {
      const HotRecord& left_record = table.record_at(left);
      const HotRecord& right_record = table.record_at(right);
      if (left_record.anchor != right_record.anchor) {
        return left_record.anchor < right_record.anchor;
      }
      return left_record.suffix_check < right_record.suffix_check;
    });
    RunWriter writer(next_run_path(), count_changed_anchors(table, positions), 0);
    ContextGroup group;
    for (const std::size_t position : positions) {
      const HotRecord& record = table.record_at(position);
      if (record.dirty == 0) {
        continue;
      }
      if (record.anchor != group.anchor) {
        writer.add(group);
        group.anchor = record.anchor;
        group.records.clear();
      }
      group.records.push_back(table.stored_copy(position));
    }
    writer.add(group);
    counters_.bytes_written += writer.bytes_written();
    runs_.push_back(writer.finish());
    merge_full_tiers();
    if (pruning_allowed && stored_bytes() > capacity_bytes_) {
      ++counters_.prunes;
      PruneRule rule = choose_prune_rule();
      rule.ram = &table;
      merge_runs(0, runs_.size(), kBottomTier, rule);
    }
  }

  // Hands every stored record of each anchor to `visit`, the newest version first.
  // All reads are announced to the kernel before the first one waits, so
  // the SSD serves them together.
  template <typename Visitor>
  void load(const std::vector<std::uint64_t>& anchors, Visitor&& visit) {
    pending_reads_.clear();
    for (const std::uint64_t anchor : anchors) {
      ++counters_.anchor_loads;
      for (std::size_t run_index = runs_.size(); run_index-- > 0;) {
        const PageSpan span = pages_for_anchor(runs_[run_index], anchor);
        if (span.page_count == 0) {
          continue;
        }
        pending_reads_.push_back(PendingRead{run_index, span, anchor});
      }
    }
    // Advice only: if the kernel ignores it, reads are slower, not wrong.
    if (pending_reads_.size() > 1) {
      for (const PendingRead& read : pending_reads_) {
        ::posix_fadvise(runs_[read.run_index].file, static_cast<off_t>(read.span.first_page * kPageBytes),
                        static_cast<off_t>(read.span.page_count * kPageBytes), POSIX_FADV_WILLNEED);
      }
    }
    for (const PendingRead& read : pending_reads_) {
      read_group(read, visit);
    }
  }

  std::uint64_t stored_bytes() const {
    std::uint64_t total = 0;
    for (const RunInfo& run : runs_) {
      total += run.file_bytes;
    }
    return total;
  }

  std::size_t memory_bytes() const {
    std::size_t total = 0;
    for (const RunInfo& run : runs_) {
      total += run.memory_bytes();
    }
    return total;
  }

  std::size_t run_count() const { return runs_.size(); }
  const ColdStoreCounters& counters() const { return counters_; }

 private:
  struct PendingRead {
    std::size_t run_index;
    PageSpan span;
    std::uint64_t anchor;
  };

  // Records whose total equals the threshold are kept with this probability;
  // higher totals always, lower never.
  struct PruneRule {
    std::size_t threshold = 0;
    double keep_fraction = 1.0;
    // Contexts held here are kept whatever their total.
    const HotTable* ram = nullptr;
  };

  static constexpr std::size_t kBottomTier = 1000;

  template <typename Visitor>
  void read_group(const PendingRead& read, Visitor& visit) {
    const std::size_t length = static_cast<std::size_t>(read.span.page_count * kPageBytes);
    read_buffer_.resize(length);
    const RunInfo& run = runs_[read.run_index];
    std::size_t got = 0;
    while (got < length) {
      const ssize_t result = ::pread(run.file, read_buffer_.data() + got, length - got,
                                     static_cast<off_t>(read.span.first_page * kPageBytes + got));
      if (result <= 0) {
        throw_system_error("cannot read", run.path);
      }
      got += static_cast<std::size_t>(result);
    }
    ++counters_.group_reads;
    counters_.random_bytes_read += length;
    parse_anchor_records(read_buffer_.data(), length, read.anchor, visit);
  }

  static std::uint64_t count_changed_anchors(const HotTable& table, const std::vector<std::size_t>& sorted_positions) {
    std::uint64_t anchors = 0;
    std::uint64_t previous = 0;
    for (const std::size_t position : sorted_positions) {
      const HotRecord& record = table.record_at(position);
      if (record.dirty != 0 && record.anchor != previous) {
        ++anchors;
        previous = record.anchor;
      }
    }
    return anchors;
  }

  // Runs are kept oldest first and their tiers never rise from older to
  // newer, so the runs of one tier are always neighbours.
  void merge_full_tiers() {
    bool merged = true;
    while (merged) {
      merged = false;
      for (std::size_t first = 0; first < runs_.size(); ++first) {
        const std::size_t tier = runs_[first].tier;
        std::size_t last = first;
        while (last < runs_.size() && runs_[last].tier == tier) {
          ++last;
        }
        if (tier != kBottomTier && last - first >= kRunsPerTier) {
          merge_runs(first, last, tier + 1, PruneRule{});
          merged = true;
          break;
        }
        first = last - 1;
      }
    }
  }

  // Chooses the lowest total to keep so that the record bytes kept come to
  // kPruneTargetShare of the store, judged from the runs' tallies. The
  // tallies count a context once per run, so a little more is dropped than
  // aimed at.
  PruneRule choose_prune_rule() const {
    TotalHistogram bytes_by_total{};
    std::uint64_t record_bytes = 0;
    for (const RunInfo& run : runs_) {
      for (std::size_t total = 0; total < kTotalClasses; ++total) {
        bytes_by_total[total] += run.bytes_by_total[total];
        record_bytes += run.bytes_by_total[total];
      }
    }
    const double record_share_of_file = static_cast<double>(record_bytes) / static_cast<double>(stored_bytes());
    const double target = kPruneTargetShare * static_cast<double>(capacity_bytes_) * record_share_of_file;
    double kept = 0.0;
    for (std::size_t total = kTotalClasses; total-- > 0;) {
      const auto bytes = static_cast<double>(bytes_by_total[total]);
      if (kept + bytes >= target && bytes > 0.0) {
        return PruneRule{total, (target - kept) / bytes};
      }
      kept += bytes;
    }
    return PruneRule{};
  }

  static bool survives(const StoredRecord& record, const PruneRule& rule) {
    const std::size_t total = std::min<std::size_t>(total_count(record), kTotalClasses - 1);
    if (total > rule.threshold) {
      return true;
    }
    constexpr double kHashRange = 18446744073709551616.0;
    const std::uint64_t hash = chunk_graph::combine_hash(record.anchor, record.suffix_check);
    if (total == rule.threshold && static_cast<double>(hash) / kHashRange < rule.keep_fraction) {
      return true;
    }
    return rule.ram != nullptr && rule.ram->contains(record.anchor, record.suffix_check);
  }

  // Merges runs [first, last) into one run of `tier`. Where runs hold the
  // same context, the newest run's version wins.
  void merge_runs(std::size_t first, std::size_t last, std::size_t tier, const PruneRule& rule) {
    ++counters_.merges;
    std::uint64_t expected_anchors = 0;
    for (std::size_t index = first; index < last; ++index) {
      expected_anchors += runs_[index].anchor_count;
    }
    std::vector<RunReader> readers;
    readers.reserve(last - first);
    for (std::size_t index = last; index-- > first;) {
      readers.emplace_back(runs_[index]);
    }
    RunWriter writer(next_run_path(), expected_anchors, tier);
    ContextGroup merged;
    while (true) {
      const std::uint64_t anchor = smallest_anchor(readers);
      if (anchor == 0) {
        break;
      }
      merged.anchor = anchor;
      merged.records.clear();
      for (RunReader& reader : readers) {
        if (reader.done() || reader.group().anchor != anchor) {
          continue;
        }
        merged.records.insert(merged.records.end(), reader.group().records.begin(), reader.group().records.end());
        reader.advance();
      }
      keep_newest_surviving(merged, rule);
      writer.add(merged);
    }
    for (const RunReader& reader : readers) {
      counters_.merge_bytes_read += reader.bytes_read();
    }
    counters_.bytes_written += writer.bytes_written();
    RunInfo merged_run = writer.finish();
    for (std::size_t index = first; index < last; ++index) {
      ::close(runs_[index].file);
      if (::unlink(runs_[index].path.c_str()) != 0) {
        throw_system_error("cannot delete", runs_[index].path);
      }
    }
    runs_.erase(runs_.begin() + static_cast<std::ptrdiff_t>(first), runs_.begin() + static_cast<std::ptrdiff_t>(last));
    runs_.insert(runs_.begin() + static_cast<std::ptrdiff_t>(first), std::move(merged_run));
  }

  // Zero when every reader is done (real anchors are odd).
  static std::uint64_t smallest_anchor(const std::vector<RunReader>& readers) {
    std::uint64_t smallest = 0;
    for (const RunReader& reader : readers) {
      if (reader.done()) {
        continue;
      }
      if (smallest == 0 || reader.group().anchor < smallest) {
        smallest = reader.group().anchor;
      }
    }
    return smallest;
  }

  // The records arrive newest run first; a stable sort keeps that order
  // among copies of one context, so the first copy is the newest.
  static void keep_newest_surviving(ContextGroup& group, const PruneRule& rule) {
    std::stable_sort(group.records.begin(), group.records.end(), [](const StoredRecord& left, const StoredRecord& right) {
      return left.suffix_check < right.suffix_check;
    });
    std::vector<StoredRecord> kept;
    kept.reserve(group.records.size());
    for (const StoredRecord& record : group.records) {
      if (!kept.empty() && kept.back().suffix_check == record.suffix_check) {
        continue;
      }
      kept.push_back(record);
    }
    std::erase_if(kept, [&rule](const StoredRecord& record) { return !survives(record, rule); });
    group.records = std::move(kept);
  }

  std::string next_run_path() {
    ++run_files_created_;
    return folder_ + "/run_" + std::to_string(run_files_created_) + ".bin";
  }

  std::string folder_;
  std::uint64_t capacity_bytes_;
  std::vector<RunInfo> runs_;
  std::vector<PendingRead> pending_reads_;
  std::vector<std::uint8_t> read_buffer_;
  std::uint64_t run_files_created_ = 0;
  ColdStoreCounters counters_;
};

}  // namespace localmind::contest::ssd_walker
