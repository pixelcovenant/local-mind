#pragma once

#include <cstdint>
#include <random>
#include <string>

#include <torch/torch.h>

namespace localmind {

// Control bytes of the chat format (see tools/prepare_conversations.py).
inline constexpr std::uint8_t kDocumentSeparator = 0x00;
inline constexpr std::uint8_t kUserTurn = 0x01;
inline constexpr std::uint8_t kAssistantTurn = 0x02;
inline constexpr std::uint8_t kTurnEnd = 0x03;

// A file of training bytes, memory-mapped read-only: the operating system
// pages it in from the SSD as windows are read, so it never has to fit in RAM.
class ByteFile {
 public:
  explicit ByteFile(const std::string& path);
  ~ByteFile();
  ByteFile(const ByteFile&) = delete;
  ByteFile& operator=(const ByteFile&) = delete;

  std::int64_t size() const { return size_; }
  const std::uint8_t* data() const { return data_; }

  // Copies window_bytes bytes starting at a random position into row of
  // batch (an int64 CPU tensor of shape [batch, window_bytes]).
  void copy_random_window(torch::Tensor& batch, std::int64_t row, std::mt19937_64& generator) const;

 private:
  const std::uint8_t* data_ = nullptr;
  std::int64_t size_ = 0;
};

// A batch of random windows: inputs are bytes 0..n-1 of each window, targets
// bytes 1..n. Each row comes from second_file with probability
// second_file_share (second_file may be null when the share is zero).
struct ByteBatch {
  torch::Tensor inputs;
  torch::Tensor targets;
};

ByteBatch sample_batch(const ByteFile& first_file, const ByteFile* second_file, double second_file_share,
                       std::int64_t batch_size, std::int64_t context_bytes, std::mt19937_64& generator);

}  // namespace localmind
