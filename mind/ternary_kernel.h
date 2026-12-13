#pragma once

#include <cstdint>
#include <vector>

#include <torch/torch.h>

namespace localmind {

// A 1.58-bit weight matrix packed for chat on the CPU: each weight is
// -1, 0 or +1 times one scale, stored as two bits (a "plus" bit and a
// "minus" bit). The PMM's dense weights then take about 4.4 MB instead of
// 70 MB in 32-bit, small enough to stay in the CPU's cache, so chat is no
// longer limited by RAM speed. Multiplying needs only additions and
// subtractions of the input.
class PackedTernaryMatrix {
 public:
  // weight: float [rows, columns] whose entries are each -scale, 0 or
  // +scale (TernaryLinear's effective weight). columns must be a multiple of 8.
  explicit PackedTernaryMatrix(const torch::Tensor& weight);

  // output[row] = sum over columns of weight[row][column] * input[column],
  // for rows first .. last-1 (so threads can share one matrix).
  void multiply_rows(const float* input, float* output, std::int64_t first, std::int64_t last) const;
  void multiply(const float* input, float* output) const { multiply_rows(input, output, 0, rows_); }

  std::int64_t rows() const { return rows_; }
  std::int64_t columns() const { return columns_; }

 private:
  std::int64_t rows_ = 0;
  std::int64_t columns_ = 0;
  std::int64_t bytes_per_row_ = 0;
  float scale_ = 0.0F;
  std::vector<std::uint8_t> plus_bits_;   // bit b of byte g in a row: column 8g+b is +1
  std::vector<std::uint8_t> minus_bits_;  // the same for -1
};

}  // namespace localmind
