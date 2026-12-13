#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/torch.h>

struct io_uring;

namespace localmind {

// One row of one page table (tables in PmmModel::memory_values() order).
struct PageAddress {
  std::size_t table = 0;
  std::int64_t row = 0;
};

// A read in progress: rows found in the RAM cache are copied in at once;
// the others were sent to the SSD and arrive in finish_read.
struct PendingRead {
  std::uint64_t id = 0;
  std::int64_t row_width = 0;
  std::size_t row_count = 0;
  std::vector<std::uint8_t> row_data;  // [row_count][row_width] 16-bit values
  // Rows read from the SSD: their place in row_data, their cache key, and
  // where the row sits inside the aligned block that was read.
  std::vector<std::size_t> missing_rows;
  std::vector<std::uint64_t> missing_keys;
  std::vector<std::int64_t> row_offsets_in_block;
  std::int64_t block_bytes = 0;
  std::shared_ptr<std::uint8_t> blocks;
};

// Writes every page table as 16-bit rows, one file per table, plus a stamp
// naming the checkpoint step they came from.
void export_page_tables(const std::vector<torch::Tensor>& tables, const std::string& folder, std::int64_t checkpoint_step);
// True when folder holds page files written from this checkpoint step.
bool page_tables_match(const std::string& folder, std::int64_t checkpoint_step);

// Reads single page rows from the SSD while chat runs (outline PART 2):
// pages are never loaded into RAM or graphics memory as a whole.
// Uses io_uring (liburing, approved by the owner on 2026-12-12) from one
// thread, and direct reads that skip the operating system's file cache, so
// every row really comes from the SSD. Direct reads must cover whole
// file-system blocks (4 KiB on the owner's btrfs; btrfs quietly falls back
// to the file cache for smaller reads), so each row's whole block is read.
// Recently used rows are kept in a RAM cache of a set size (the outline's
// RAM page cache), so the most-used pages do not cost an SSD trip.
class PageStore {
 public:
  // cache_megabytes 0 turns the RAM cache off: every row comes from the SSD.
  PageStore(const std::string& folder, std::vector<std::array<std::int64_t, 2>> table_shapes, std::int64_t cache_megabytes);
  ~PageStore();
  PageStore(const PageStore&) = delete;
  PageStore& operator=(const PageStore&) = delete;

  // Sends the reads and returns at once; all addresses must be in tables of
  // the same row width.
  PendingRead start_read(const std::vector<PageAddress>& addresses);
  // Waits for the reads; returns float rows [row_count, row_width] in the
  // order the addresses were given.
  torch::Tensor finish_read(PendingRead& pending);

  std::int64_t rows_read() const { return rows_read_; }
  std::int64_t rows_from_ssd() const { return rows_from_ssd_; }
  // Time inside start_read and finish_read together.
  double seconds_reading() const { return seconds_reading_; }

 private:
  void collect_one_completion();
  // The cache slot holding key, or -1.
  std::int64_t cached_slot(std::uint64_t key);
  void remember(std::uint64_t key, const std::uint8_t* row, std::int64_t row_bytes);

  std::vector<std::array<std::int64_t, 2>> table_shapes_;
  std::int64_t block_bytes_ = 0;
  std::vector<int> files_;
  std::unique_ptr<io_uring> ring_;
  std::uint64_t next_read_id_ = 1;
  struct ReadProgress {
    std::size_t blocks_done = 0;
    int block_bytes = 0;
  };
  std::map<std::uint64_t, ReadProgress> reads_in_flight_;
  std::int64_t rows_read_ = 0;
  std::int64_t rows_from_ssd_ = 0;

  // The RAM cache: fixed slots, replaced by the "clock" rule (a slot used
  // since the hand last passed gets a second chance).
  std::int64_t cache_slot_bytes_ = 0;
  std::size_t cache_slot_count_ = 0;
  std::vector<std::uint8_t> cache_data_;
  std::vector<std::uint64_t> cache_keys_;
  std::vector<std::uint8_t> cache_recently_used_;
  std::unordered_map<std::uint64_t, std::size_t> cache_index_;
  std::size_t clock_hand_ = 0;
  double seconds_reading_ = 0.0;
};

}  // namespace localmind
