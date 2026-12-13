#include "mind/byte_data.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace localmind {

ByteFile::ByteFile(const std::string& path) {
  const int descriptor = ::open(path.c_str(), O_RDONLY);
  if (descriptor < 0) {
    throw std::system_error(errno, std::generic_category(), "open " + path);
  }
  struct stat file_status {};
  if (::fstat(descriptor, &file_status) != 0) {
    const int error = errno;
    ::close(descriptor);
    throw std::system_error(error, std::generic_category(), "fstat " + path);
  }
  size_ = static_cast<std::int64_t>(file_status.st_size);
  if (size_ < 2) {
    ::close(descriptor);
    throw std::runtime_error("training file is too small: " + path);
  }
  void* mapping = ::mmap(nullptr, static_cast<std::size_t>(size_), PROT_READ, MAP_PRIVATE, descriptor, 0);
  const int map_error = errno;
  // The mapping stays valid after the descriptor is closed.
  ::close(descriptor);
  if (mapping == MAP_FAILED) {
    throw std::system_error(map_error, std::generic_category(), "mmap " + path);
  }
  // Windows are read at random places, so read-ahead would only waste RAM.
  ::madvise(mapping, static_cast<std::size_t>(size_), MADV_RANDOM);
  data_ = static_cast<const std::uint8_t*>(mapping);
}

ByteFile::~ByteFile() {
  ::munmap(const_cast<std::uint8_t*>(data_), static_cast<std::size_t>(size_));
}

void ByteFile::copy_random_window(torch::Tensor& batch, std::int64_t row, std::mt19937_64& generator) const {
  const std::int64_t window_bytes = batch.size(1);
  if (window_bytes > size_) {
    throw std::runtime_error("training file is shorter than one window");
  }
  std::uniform_int_distribution<std::int64_t> pick_start(0, size_ - window_bytes);
  const std::int64_t start = pick_start(generator);
  auto rows = batch.accessor<std::int64_t, 2>();
  for (std::int64_t offset = 0; offset < window_bytes; ++offset) {
    rows[row][offset] = data_[start + offset];
  }
}

ByteBatch sample_batch(const ByteFile& first_file, const ByteFile* second_file, double second_file_share,
                       std::int64_t batch_size, std::int64_t context_bytes, std::mt19937_64& generator) {
  if (second_file_share > 0.0 && second_file == nullptr) {
    throw std::invalid_argument("sample_batch: a share for the second file needs a second file");
  }
  const std::int64_t window_bytes = context_bytes + 1;
  torch::Tensor windows = torch::empty({batch_size, window_bytes}, torch::kInt64);
  std::bernoulli_distribution use_second_file(second_file_share);
  for (std::int64_t row = 0; row < batch_size; ++row) {
    if (second_file != nullptr && use_second_file(generator)) {
      second_file->copy_random_window(windows, row, generator);
    } else {
      first_file.copy_random_window(windows, row, generator);
    }
  }
  ByteBatch batch;
  batch.inputs = windows.slice(1, 0, context_bytes);
  batch.targets = windows.slice(1, 1, window_bytes);
  return batch;
}

}  // namespace localmind
