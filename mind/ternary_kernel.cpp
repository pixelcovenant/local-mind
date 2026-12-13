#include "mind/ternary_kernel.h"

#include <immintrin.h>

#include <array>
#include <stdexcept>

namespace localmind {

namespace {

constexpr std::int64_t kBitsPerByte = 8;
// Bytes of bits handled per loop turn: four independent running sums let
// the CPU work on four groups at once instead of waiting for each addition.
constexpr std::int64_t kGroupsPerTurn = 4;

// For each byte value, 8 float masks: all bits set where the byte's bit is
// set. "and" with 8 inputs keeps exactly the inputs that bit selects.
struct ByteMasks {
  alignas(32) std::array<std::array<std::uint32_t, 8>, 256> masks{};
  ByteMasks() {
    for (std::size_t value = 0; value < 256; ++value) {
      for (std::size_t bit = 0; bit < kBitsPerByte; ++bit) {
        masks[value][bit] = ((value >> bit) & 1U) != 0 ? 0xFFFFFFFFU : 0U;
      }
    }
  }
};

const ByteMasks& byte_masks() {
  static const ByteMasks masks;
  return masks;
}

float row_sum_plain(const std::uint8_t* plus, const std::uint8_t* minus, const float* input, std::int64_t groups) {
  float sum = 0.0F;
  for (std::int64_t group = 0; group < groups; ++group) {
    for (std::int64_t bit = 0; bit < kBitsPerByte; ++bit) {
      const float value = input[group * kBitsPerByte + bit];
      if (((plus[group] >> bit) & 1U) != 0) {
        sum += value;
      }
      if (((minus[group] >> bit) & 1U) != 0) {
        sum -= value;
      }
    }
  }
  return sum;
}

using MaskTable = std::array<std::array<std::uint32_t, kBitsPerByte>, 256>;

__attribute__((target("avx2"))) inline __m256 masked_sum(const MaskTable& masks, const float* input, std::uint8_t plus,
                                                         std::uint8_t minus) {
  const __m256 values = _mm256_loadu_ps(input);
  const __m256 plus_mask = _mm256_load_ps(reinterpret_cast<const float*>(masks[plus].data()));
  const __m256 minus_mask = _mm256_load_ps(reinterpret_cast<const float*>(masks[minus].data()));
  return _mm256_sub_ps(_mm256_and_ps(values, plus_mask), _mm256_and_ps(values, minus_mask));
}

__attribute__((target("avx2"))) float row_sum_avx2(const std::uint8_t* plus, const std::uint8_t* minus, const float* input,
                                                   std::int64_t groups) {
  const MaskTable& masks = byte_masks().masks;
  __m256 sums[kGroupsPerTurn] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  std::int64_t group = 0;
  for (; group + kGroupsPerTurn <= groups; group += kGroupsPerTurn) {
    for (std::int64_t lane = 0; lane < kGroupsPerTurn; ++lane) {
      const std::int64_t index = group + lane;
      sums[lane] = _mm256_add_ps(sums[lane], masked_sum(masks, input + index * kBitsPerByte, plus[index], minus[index]));
    }
  }
  for (; group < groups; ++group) {
    sums[0] = _mm256_add_ps(sums[0], masked_sum(masks, input + group * kBitsPerByte, plus[group], minus[group]));
  }
  const __m256 total = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
  // Add the 8 lanes together.
  const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
  const __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
  const __m128 single = _mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1));
  return _mm_cvtss_f32(single);
}

bool cpu_has_avx2() {
  static const bool has = __builtin_cpu_supports("avx2");
  return has;
}

}  // namespace

PackedTernaryMatrix::PackedTernaryMatrix(const torch::Tensor& weight) {
  if (weight.dim() != 2 || weight.size(1) % kBitsPerByte != 0) {
    throw std::invalid_argument("a packed ternary matrix needs a 2-D weight with a multiple of 8 columns");
  }
  const torch::Tensor values = weight.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
  rows_ = values.size(0);
  columns_ = values.size(1);
  bytes_per_row_ = columns_ / kBitsPerByte;
  scale_ = values.abs().max().item<float>();
  const torch::Tensor distinct = std::get<0>(torch::_unique(values.abs()));
  if (distinct.numel() > 2) {
    throw std::invalid_argument("the weight is not ternary: it has more than one non-zero magnitude");
  }
  plus_bits_.assign(static_cast<std::size_t>(rows_ * bytes_per_row_), 0);
  minus_bits_.assign(static_cast<std::size_t>(rows_ * bytes_per_row_), 0);
  const auto entries = values.accessor<float, 2>();
  for (std::int64_t row = 0; row < rows_; ++row) {
    for (std::int64_t column = 0; column < columns_; ++column) {
      const std::size_t byte = static_cast<std::size_t>(row * bytes_per_row_ + column / kBitsPerByte);
      const auto bit = static_cast<std::uint8_t>(1U << (column % kBitsPerByte));
      if (entries[row][column] > 0.0F) {
        plus_bits_[byte] = static_cast<std::uint8_t>(plus_bits_[byte] | bit);
      } else if (entries[row][column] < 0.0F) {
        minus_bits_[byte] = static_cast<std::uint8_t>(minus_bits_[byte] | bit);
      }
    }
  }
}

void PackedTernaryMatrix::multiply_rows(const float* input, float* output, std::int64_t first, std::int64_t last) const {
  const bool use_avx2 = cpu_has_avx2();
  for (std::int64_t row = first; row < last; ++row) {
    const std::uint8_t* plus = plus_bits_.data() + row * bytes_per_row_;
    const std::uint8_t* minus = minus_bits_.data() + row * bytes_per_row_;
    float sum = 0.0F;
    if (use_avx2) {
      sum = row_sum_avx2(plus, minus, input, bytes_per_row_);
    } else {
      sum = row_sum_plain(plus, minus, input, bytes_per_row_);
    }
    output[row] = sum * scale_;
  }
}

}  // namespace localmind
