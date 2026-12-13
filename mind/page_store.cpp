#include "mind/page_store.h"

#include <fcntl.h>
#include <liburing.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace localmind {

namespace {

namespace fs = std::filesystem;

constexpr const char* kStampFile = "stamp.txt";
constexpr unsigned kRingEntries = 256;
constexpr int kRowIndexBits = 32;
constexpr int kTableKeyBits = 40;
constexpr std::int64_t kBytesPerValue = 2;
constexpr std::int64_t kBytesPerMegabyte = 1 << 20;
constexpr std::uint64_t kEmptySlot = ~std::uint64_t{0};

std::uint64_t cache_key(const PageAddress& address) {
  return (static_cast<std::uint64_t>(address.table) << kTableKeyBits) | static_cast<std::uint64_t>(address.row);
}

std::string table_file_name(std::size_t table) { return "table_" + std::to_string(table) + ".bin"; }

std::shared_ptr<std::uint8_t> aligned_buffer(std::size_t alignment, std::size_t bytes) {
  void* memory = nullptr;
  if (posix_memalign(&memory, alignment, bytes) != 0) {
    throw std::runtime_error("could not allocate a page read buffer");
  }
  return std::shared_ptr<std::uint8_t>(static_cast<std::uint8_t*>(memory), [](std::uint8_t* pointer) { std::free(pointer); });
}

std::int64_t file_system_block_bytes(const std::string& folder) {
  struct statvfs details {};
  if (statvfs(folder.c_str(), &details) != 0) {
    throw std::runtime_error("could not read the file system block size of " + folder);
  }
  return static_cast<std::int64_t>(details.f_bsize);
}

}  // namespace

void export_page_tables(const std::vector<torch::Tensor>& tables, const std::string& folder, std::int64_t checkpoint_step) {
  fs::create_directories(folder);
  // A stale stamp must never describe new files: remove it first, write it last.
  fs::remove(fs::path(folder) / kStampFile);
  for (std::size_t index = 0; index < tables.size(); ++index) {
    const torch::Tensor rows = tables[index].detach().to(torch::kCPU).to(torch::kHalf).contiguous();
    std::ofstream file(fs::path(folder) / table_file_name(index), std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char*>(rows.data_ptr()), static_cast<std::streamsize>(rows.numel() * kBytesPerValue));
    if (!file) {
      throw std::runtime_error("could not write page table " + std::to_string(index) + " in " + folder);
    }
  }
  std::ofstream stamp(fs::path(folder) / kStampFile);
  stamp << checkpoint_step << "\n";
  if (!stamp) {
    throw std::runtime_error("could not write the page stamp in " + folder);
  }
}

bool page_tables_match(const std::string& folder, std::int64_t checkpoint_step) {
  std::ifstream stamp(fs::path(folder) / kStampFile);
  std::int64_t written_step = -1;
  if (!(stamp >> written_step)) {
    return false;
  }
  return written_step == checkpoint_step;
}

PageStore::PageStore(const std::string& folder, std::vector<std::array<std::int64_t, 2>> table_shapes, std::int64_t cache_megabytes)
    : table_shapes_(std::move(table_shapes)), block_bytes_(file_system_block_bytes(folder)), ring_(std::make_unique<io_uring>()) {
  if (cache_megabytes < 0) {
    throw std::invalid_argument("page_cache_megabytes must be 0 or more");
  }
  for (std::size_t index = 0; index < table_shapes_.size(); ++index) {
    const std::int64_t row_bytes = table_shapes_[index][1] * kBytesPerValue;
    cache_slot_bytes_ = std::max(cache_slot_bytes_, row_bytes);
    if (block_bytes_ % row_bytes != 0 && row_bytes % block_bytes_ != 0) {
      throw std::invalid_argument("page rows must divide, or be a multiple of, the file system block (" +
                                  std::to_string(block_bytes_) + " bytes)");
    }
    const fs::path path = fs::path(folder) / table_file_name(index);
    const std::int64_t expected = table_shapes_[index][0] * row_bytes;
    if (!fs::exists(path) || static_cast<std::int64_t>(fs::file_size(path)) != expected) {
      throw std::runtime_error(path.string() + " is missing or has the wrong size");
    }
    const int file = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (file < 0) {
      throw std::runtime_error("could not open " + path.string() + ": " + std::strerror(errno));
    }
    files_.push_back(file);
  }
  if (cache_slot_bytes_ > 0) {
    cache_slot_count_ = static_cast<std::size_t>(cache_megabytes * kBytesPerMegabyte / cache_slot_bytes_);
  }
  cache_data_.resize(cache_slot_count_ * static_cast<std::size_t>(cache_slot_bytes_));
  cache_keys_.assign(cache_slot_count_, kEmptySlot);
  cache_recently_used_.assign(cache_slot_count_, 0);
  const int result = io_uring_queue_init(kRingEntries, ring_.get(), 0);
  if (result < 0) {
    for (const int file : files_) {
      ::close(file);
    }
    throw std::runtime_error(std::string("io_uring could not start: ") + std::strerror(-result));
  }
}

PageStore::~PageStore() {
  io_uring_queue_exit(ring_.get());
  for (const int file : files_) {
    ::close(file);
  }
}

PendingRead PageStore::start_read(const std::vector<PageAddress>& addresses) {
  if (addresses.empty()) {
    throw std::invalid_argument("start_read needs at least one address");
  }
  const auto read_start = std::chrono::steady_clock::now();
  PendingRead pending;
  pending.id = next_read_id_++;
  pending.row_width = table_shapes_.at(addresses[0].table)[1];
  pending.row_count = addresses.size();
  const std::int64_t row_bytes = pending.row_width * kBytesPerValue;
  pending.row_data.resize(addresses.size() * static_cast<std::size_t>(row_bytes));
  pending.block_bytes = std::max(row_bytes, block_bytes_);

  for (std::size_t index = 0; index < addresses.size(); ++index) {
    const PageAddress& address = addresses[index];
    const auto& shape = table_shapes_.at(address.table);
    if (shape[1] != pending.row_width || address.row < 0 || address.row >= shape[0]) {
      throw std::out_of_range("page address outside its table, or tables of different widths in one read");
    }
    const std::uint64_t key = cache_key(address);
    const std::int64_t slot = cached_slot(key);
    if (slot >= 0) {
      std::memcpy(pending.row_data.data() + index * static_cast<std::size_t>(row_bytes),
                  cache_data_.data() + slot * cache_slot_bytes_, static_cast<std::size_t>(row_bytes));
      continue;
    }
    const std::int64_t row_start = address.row * row_bytes;
    const std::int64_t block_start = row_start - row_start % pending.block_bytes;
    pending.missing_rows.push_back(index);
    pending.missing_keys.push_back(key);
    pending.row_offsets_in_block.push_back(row_start - block_start);
  }

  reads_in_flight_[pending.id] = ReadProgress{0, static_cast<int>(pending.block_bytes)};
  if (!pending.missing_rows.empty()) {
    pending.blocks = aligned_buffer(static_cast<std::size_t>(block_bytes_),
                                    static_cast<std::size_t>(pending.block_bytes) * pending.missing_rows.size());
    for (std::size_t missing = 0; missing < pending.missing_rows.size(); ++missing) {
      const PageAddress& address = addresses[pending.missing_rows[missing]];
      const std::int64_t block_start = address.row * row_bytes - pending.row_offsets_in_block[missing];
      io_uring_sqe* entry = io_uring_get_sqe(ring_.get());
      if (entry == nullptr) {
        io_uring_submit(ring_.get());
        entry = io_uring_get_sqe(ring_.get());
      }
      if (entry == nullptr) {
        throw std::runtime_error("io_uring has no free entry");
      }
      std::uint8_t* target = pending.blocks.get() + static_cast<std::int64_t>(missing) * pending.block_bytes;
      io_uring_prep_read(entry, files_[address.table], target, static_cast<unsigned>(pending.block_bytes),
                         static_cast<std::uint64_t>(block_start));
      io_uring_sqe_set_data64(entry, (pending.id << kRowIndexBits) | missing);
    }
    const int submitted = io_uring_submit(ring_.get());
    if (submitted < 0) {
      throw std::runtime_error(std::string("io_uring submit failed: ") + std::strerror(-submitted));
    }
  }
  seconds_reading_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - read_start).count();
  return pending;
}

void PageStore::collect_one_completion() {
  io_uring_cqe* completion = nullptr;
  const int result = io_uring_wait_cqe(ring_.get(), &completion);
  if (result < 0) {
    throw std::runtime_error(std::string("io_uring wait failed: ") + std::strerror(-result));
  }
  const std::uint64_t data = io_uring_cqe_get_data64(completion);
  const int bytes = completion->res;
  io_uring_cqe_seen(ring_.get(), completion);
  if (bytes < 0) {
    throw std::runtime_error(std::string("page read failed: ") + std::strerror(-bytes));
  }
  const std::uint64_t read_id = data >> kRowIndexBits;
  auto found = reads_in_flight_.find(read_id);
  if (found == reads_in_flight_.end()) {
    throw std::logic_error("a page read finished that nobody is waiting for");
  }
  if (bytes != found->second.block_bytes) {
    throw std::runtime_error("page read returned " + std::to_string(bytes) + " bytes instead of " +
                             std::to_string(found->second.block_bytes));
  }
  ++found->second.blocks_done;
}

torch::Tensor PageStore::finish_read(PendingRead& pending) {
  const auto wait_start = std::chrono::steady_clock::now();
  while (reads_in_flight_.at(pending.id).blocks_done < pending.missing_rows.size()) {
    collect_one_completion();
  }
  reads_in_flight_.erase(pending.id);
  const std::int64_t row_bytes = pending.row_width * kBytesPerValue;
  for (std::size_t missing = 0; missing < pending.missing_rows.size(); ++missing) {
    const std::uint8_t* row =
        pending.blocks.get() + static_cast<std::int64_t>(missing) * pending.block_bytes + pending.row_offsets_in_block[missing];
    std::memcpy(pending.row_data.data() + pending.missing_rows[missing] * static_cast<std::size_t>(row_bytes), row,
                static_cast<std::size_t>(row_bytes));
    remember(pending.missing_keys[missing], row, row_bytes);
  }
  rows_read_ += static_cast<std::int64_t>(pending.row_count);
  rows_from_ssd_ += static_cast<std::int64_t>(pending.missing_rows.size());
  const torch::Tensor rows = torch::from_blob(pending.row_data.data(),
                                              {static_cast<std::int64_t>(pending.row_count), pending.row_width}, torch::kHalf);
  torch::Tensor result = rows.to(torch::kFloat32);
  seconds_reading_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count();
  return result;
}

std::int64_t PageStore::cached_slot(std::uint64_t key) {
  const auto found = cache_index_.find(key);
  if (found == cache_index_.end()) {
    return -1;
  }
  cache_recently_used_[found->second] = 1;
  return static_cast<std::int64_t>(found->second);
}

void PageStore::remember(std::uint64_t key, const std::uint8_t* row, std::int64_t row_bytes) {
  if (cache_slot_count_ == 0 || cache_index_.count(key) > 0) {
    return;
  }
  while (cache_recently_used_[clock_hand_] != 0) {
    cache_recently_used_[clock_hand_] = 0;
    clock_hand_ = (clock_hand_ + 1) % cache_slot_count_;
  }
  const std::size_t slot = clock_hand_;
  clock_hand_ = (clock_hand_ + 1) % cache_slot_count_;
  if (cache_keys_[slot] != kEmptySlot) {
    cache_index_.erase(cache_keys_[slot]);
  }
  cache_keys_[slot] = key;
  cache_recently_used_[slot] = 1;
  cache_index_[key] = slot;
  std::memcpy(cache_data_.data() + static_cast<std::int64_t>(slot) * cache_slot_bytes_, row, static_cast<std::size_t>(row_bytes));
}

}  // namespace localmind
