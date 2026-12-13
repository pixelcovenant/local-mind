#pragma once

// One run of the cold store: a file on the SSD holding context groups sorted
// by anchor. A group is every context of one anchor:
//   anchor (8 bytes), group length in bytes (4), record count (2), then per record
//   suffix check (4), byte count n (1), n bytes, n counts (2 each).
// Groups never cross a page boundary, except a group longer than a page,
// which starts a page and is followed by padding. Zero padding (anchor 0)
// ends a page. In RAM the run keeps the anchor that starts each page, so a
// lookup reads exactly the pages of one group, and a Bloom filter of its
// anchors, so most lookups of absent anchors read nothing.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "contest/designs/chunk_graph/hashing.h"
#include "contest/designs/ssd_walker/hot_table.h"
#include "contest/designs/ssd_walker/tuning.h"

namespace localmind::contest::ssd_walker {

constexpr std::size_t kGroupHeaderBytes = 8 + 4 + 2;
constexpr std::size_t kRecordHeaderBytes = 4 + 1;
// Record totals are tallied up to this value for choosing what to prune.
constexpr std::size_t kTotalClasses = 64;

struct ContextGroup {
  std::uint64_t anchor = 0;
  // Sorted by suffix check.
  std::vector<StoredRecord> records;
};

// Bytes stored per record total (capped at kTotalClasses - 1): what pruning
// by total would free.
using TotalHistogram = std::array<std::uint64_t, kTotalClasses>;

inline std::size_t stored_record_bytes(const StoredRecord& record) {
  return kRecordHeaderBytes + record.used * (1 + sizeof(std::uint16_t));
}

inline std::size_t stored_group_bytes(const ContextGroup& group) {
  std::size_t bytes = kGroupHeaderBytes;
  for (const StoredRecord& record : group.records) {
    bytes += stored_record_bytes(record);
  }
  return bytes;
}

[[noreturn]] inline void throw_system_error(const std::string& what, const std::string& path) {
  throw std::runtime_error("ssd_walker: " + what + " " + path + ": " + std::strerror(errno));
}

class BloomFilter {
 public:
  explicit BloomFilter(std::uint64_t expected_anchors)
      : bit_count_(std::max<std::uint64_t>(kWordBits, expected_anchors * kBloomBitsPerAnchor)),
        words_((bit_count_ + kWordBits - 1) / kWordBits, 0) {}

  void add(std::uint64_t anchor) {
    std::uint64_t position = chunk_graph::mix_hash(anchor);
    const std::uint64_t step = chunk_graph::mix_hash(position) | 1;
    for (std::size_t probe = 0; probe < kBloomProbes; ++probe) {
      const std::uint64_t bit = position % bit_count_;
      words_[bit / kWordBits] |= std::uint64_t{1} << (bit % kWordBits);
      position += step;
    }
  }

  bool may_contain(std::uint64_t anchor) const {
    std::uint64_t position = chunk_graph::mix_hash(anchor);
    const std::uint64_t step = chunk_graph::mix_hash(position) | 1;
    for (std::size_t probe = 0; probe < kBloomProbes; ++probe) {
      const std::uint64_t bit = position % bit_count_;
      if ((words_[bit / kWordBits] & (std::uint64_t{1} << (bit % kWordBits))) == 0) {
        return false;
      }
      position += step;
    }
    return true;
  }

  std::size_t memory_bytes() const { return words_.size() * sizeof(std::uint64_t); }

 private:
  static constexpr std::uint64_t kWordBits = 64;
  std::uint64_t bit_count_;
  std::vector<std::uint64_t> words_;
};

// What stays in RAM about a run on the SSD.
struct RunInfo {
  std::string path;
  int file = -1;
  std::uint64_t file_bytes = 0;
  std::uint64_t anchor_count = 0;
  // The anchor of the group that starts (or continues) on each page.
  std::vector<std::uint64_t> page_anchors;
  BloomFilter bloom{0};
  TotalHistogram bytes_by_total{};
  // Runs of one tier are merged together; pruning merges make the bottom tier.
  std::size_t tier = 0;

  std::size_t memory_bytes() const { return page_anchors.size() * sizeof(std::uint64_t) + bloom.memory_bytes(); }
};

// The pages to read for one anchor in one run (none if it is surely absent).
struct PageSpan {
  std::uint64_t first_page = 0;
  std::uint64_t page_count = 0;
};

inline PageSpan pages_for_anchor(const RunInfo& run, std::uint64_t anchor) {
  if (!run.bloom.may_contain(anchor)) {
    return {};
  }
  const std::vector<std::uint64_t>& anchors = run.page_anchors;
  const auto first_at_or_after = std::lower_bound(anchors.begin(), anchors.end(), anchor);
  const auto page = static_cast<std::uint64_t>(first_at_or_after - anchors.begin());
  if (first_at_or_after != anchors.end() && *first_at_or_after == anchor) {
    const auto past_group = std::upper_bound(first_at_or_after, anchors.end(), anchor);
    return PageSpan{page, static_cast<std::uint64_t>(past_group - first_at_or_after)};
  }
  if (page == 0) {
    return {};
  }
  // The page before holds the group if any; unless that page only continues a long group.
  const bool previous_is_continuation = page >= 2 && anchors[page - 2] == anchors[page - 1];
  if (previous_is_continuation) {
    return {};
  }
  return PageSpan{page - 1, 1};
}

// Hands each record of `anchor`, read from bytes that start at a group, to
// `visit`. One record object is reused, since a group can hold hundreds.
template <typename Visitor>
void parse_anchor_records(const std::uint8_t* bytes, std::size_t length, std::uint64_t anchor, Visitor&& visit) {
  std::size_t offset = 0;
  while (offset + kGroupHeaderBytes <= length) {
    std::uint64_t group_anchor = 0;
    std::uint32_t group_bytes = 0;
    std::uint16_t record_count = 0;
    std::memcpy(&group_anchor, bytes + offset, sizeof(group_anchor));
    std::memcpy(&group_bytes, bytes + offset + 8, sizeof(group_bytes));
    std::memcpy(&record_count, bytes + offset + 12, sizeof(record_count));
    if (group_anchor == 0 || group_anchor > anchor || offset + group_bytes > length) {
      return;
    }
    if (group_anchor < anchor) {
      offset += group_bytes;
      continue;
    }
    std::size_t record_offset = offset + kGroupHeaderBytes;
    StoredRecord record;
    record.anchor = anchor;
    for (std::uint16_t index = 0; index < record_count; ++index) {
      std::memcpy(&record.suffix_check, bytes + record_offset, sizeof(record.suffix_check));
      record.used = bytes[record_offset + 4];
      if (record.used > kWideSymbols) {
        throw std::runtime_error("ssd_walker: a stored record is damaged");
      }
      record_offset += kRecordHeaderBytes;
      std::memcpy(record.symbols, bytes + record_offset, record.used);
      record_offset += record.used;
      std::memcpy(record.counts, bytes + record_offset, record.used * sizeof(std::uint16_t));
      record_offset += record.used * sizeof(std::uint16_t);
      visit(record);
    }
    return;
  }
}

// Writes groups in anchor order to a new run file, through one large buffer.
class RunWriter {
 public:
  RunWriter(const std::string& path, std::uint64_t expected_anchors, std::size_t tier) {
    run_.path = path;
    run_.tier = tier;
    run_.bloom = BloomFilter(expected_anchors);
    run_.file = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (run_.file < 0) {
      throw_system_error("cannot create", path);
    }
    buffer_.reserve(kStreamBufferBytes + kMaxGroupBytes + kPageBytes);
  }

  // Groups must come in increasing anchor order. A group over kMaxGroupBytes
  // first loses its least-seen records.
  void add(ContextGroup& group) {
    if (group.records.empty()) {
      return;
    }
    trim_to_limit(group);
    const std::size_t group_bytes = stored_group_bytes(group);
    const std::size_t room_in_page = kPageBytes - static_cast<std::size_t>(position_ % kPageBytes);
    if (group_bytes > room_in_page && room_in_page < kPageBytes) {
      pad_to_page_end();
    }
    if (position_ % kPageBytes == 0) {
      run_.page_anchors.push_back(group.anchor);
    }
    append_group(group, group_bytes);
    // A long group's later pages are found by its anchor too.
    const std::uint64_t end = position_;
    for (std::uint64_t page_start = (end - group_bytes) / kPageBytes * kPageBytes + kPageBytes; page_start < end;
         page_start += kPageBytes) {
      run_.page_anchors.push_back(group.anchor);
    }
    if (group_bytes > kPageBytes) {
      pad_to_page_end();
    }
    run_.bloom.add(group.anchor);
    ++run_.anchor_count;
    if (buffer_.size() >= kStreamBufferBytes) {
      flush();
    }
  }

  RunInfo finish() {
    pad_to_page_end();
    flush();
    run_.file_bytes = position_;
    return std::move(run_);
  }

  std::uint64_t bytes_written() const { return position_; }

 private:
  static void trim_to_limit(ContextGroup& group) {
    while (stored_group_bytes(group) > kMaxGroupBytes) {
      const auto least_seen = std::min_element(
          group.records.begin(), group.records.end(),
          [](const StoredRecord& left, const StoredRecord& right) { return total_count(left) < total_count(right); });
      group.records.erase(least_seen);
    }
  }

  void append_group(const ContextGroup& group, std::size_t group_bytes) {
    const auto length = static_cast<std::uint32_t>(group_bytes);
    const auto record_count = static_cast<std::uint16_t>(group.records.size());
    append_value(group.anchor);
    append_value(length);
    append_value(record_count);
    for (const StoredRecord& record : group.records) {
      append_value(record.suffix_check);
      buffer_.push_back(record.used);
      buffer_.insert(buffer_.end(), record.symbols, record.symbols + record.used);
      for (std::uint32_t index = 0; index < record.used; ++index) {
        append_value(record.counts[index]);
      }
      const std::size_t total = std::min<std::size_t>(total_count(record), kTotalClasses - 1);
      run_.bytes_by_total[total] += stored_record_bytes(record);
    }
    position_ += group_bytes;
  }

  template <typename Value>
  void append_value(Value value) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    buffer_.insert(buffer_.end(), bytes, bytes + sizeof(value));
  }

  void pad_to_page_end() {
    const auto in_page = static_cast<std::size_t>(position_ % kPageBytes);
    if (in_page == 0) {
      return;
    }
    const std::size_t padding = kPageBytes - in_page;
    buffer_.insert(buffer_.end(), padding, std::uint8_t{0});
    position_ += padding;
  }

  void flush() {
    std::size_t written = 0;
    while (written < buffer_.size()) {
      const ssize_t result = ::pwrite(run_.file, buffer_.data() + written, buffer_.size() - written,
                                      static_cast<off_t>(flushed_bytes_ + written));
      if (result < 0) {
        throw_system_error("cannot write", run_.path);
      }
      written += static_cast<std::size_t>(result);
    }
    flushed_bytes_ += buffer_.size();
    buffer_.clear();
  }

  RunInfo run_;
  std::vector<std::uint8_t> buffer_;
  std::uint64_t position_ = 0;
  std::uint64_t flushed_bytes_ = 0;
};

// Reads a run's groups in order, for merging, through one large buffer.
class RunReader {
 public:
  explicit RunReader(const RunInfo& run) : run_(run) {
    // Advice only: if the kernel ignores it, reading is slower, not wrong.
    ::posix_fadvise(run_.file, 0, 0, POSIX_FADV_SEQUENTIAL);
    advance();
  }

  bool done() const { return done_; }
  const ContextGroup& group() const { return group_; }

  void advance() {
    group_.records.clear();
    while (true) {
      refill_if_short();
      if (offset_in_file() >= run_.file_bytes) {
        done_ = true;
        return;
      }
      // The end of a page too short for a group header is padding too.
      const std::uint64_t room_in_page = kPageBytes - offset_in_file() % kPageBytes;
      std::uint64_t anchor = 0;
      if (room_in_page >= kGroupHeaderBytes) {
        std::memcpy(&anchor, buffer_.data() + buffer_offset_, sizeof(anchor));
      }
      if (anchor != 0) {
        break;
      }
      skip_to_next_page();
    }
    std::memcpy(&group_.anchor, buffer_.data() + buffer_offset_, sizeof(group_.anchor));
    std::uint32_t group_bytes = 0;
    std::memcpy(&group_bytes, buffer_.data() + buffer_offset_ + 8, sizeof(group_bytes));
    parse_anchor_records(buffer_.data() + buffer_offset_, group_bytes, group_.anchor,
                         [this](const StoredRecord& record) { group_.records.push_back(record); });
    buffer_offset_ += group_bytes;
    // A long group is followed by padding up to the next page.
    const bool inside_page = offset_in_file() % kPageBytes != 0;
    if (group_bytes > kPageBytes && inside_page) {
      skip_to_next_page();
    }
  }

  std::uint64_t bytes_read() const { return bytes_read_; }

 private:
  std::uint64_t offset_in_file() const { return buffer_file_start_ + buffer_offset_; }

  void skip_to_next_page() {
    const std::uint64_t offset = offset_in_file();
    const std::uint64_t next_page = (offset / kPageBytes + 1) * kPageBytes;
    buffer_offset_ += static_cast<std::size_t>(next_page - offset);
  }

  // Keeps at least one whole group (or the rest of the file) in the buffer.
  void refill_if_short() {
    std::size_t held = 0;
    if (buffer_offset_ < buffer_.size()) {
      held = buffer_.size() - buffer_offset_;
    }
    const std::uint64_t file_left = run_.file_bytes - std::min(run_.file_bytes, offset_in_file());
    if (held >= kMaxGroupBytes + kPageBytes || held >= file_left) {
      return;
    }
    std::vector<std::uint8_t> kept;
    if (held > 0) {
      kept.assign(buffer_.begin() + static_cast<std::ptrdiff_t>(buffer_offset_), buffer_.end());
    }
    buffer_file_start_ += buffer_offset_;
    buffer_offset_ = 0;
    const std::size_t wanted = static_cast<std::size_t>(std::min<std::uint64_t>(kStreamBufferBytes, file_left - held));
    buffer_ = std::move(kept);
    const std::size_t old_size = buffer_.size();
    buffer_.resize(old_size + wanted);
    std::size_t got = 0;
    while (got < wanted) {
      const ssize_t result = ::pread(run_.file, buffer_.data() + old_size + got, wanted - got,
                                     static_cast<off_t>(buffer_file_start_ + old_size + got));
      if (result <= 0) {
        throw_system_error("cannot read", run_.path);
      }
      got += static_cast<std::size_t>(result);
    }
    bytes_read_ += wanted;
  }

  const RunInfo& run_;
  std::vector<std::uint8_t> buffer_;
  std::uint64_t buffer_file_start_ = 0;
  std::size_t buffer_offset_ = 0;
  std::uint64_t bytes_read_ = 0;
  ContextGroup group_;
  bool done_ = false;
};

}  // namespace localmind::contest::ssd_walker
