#include "mind/hand_set_start.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace localmind {

namespace {

// Counting reads evenly spaced stretches of this size, so the counts cover
// the whole file instead of only its first books.
constexpr std::int64_t kCountingStretchBytes = 1 << 20;
constexpr std::int64_t kTwoByteContexts = kByteValues * kByteValues;
constexpr std::int64_t kThreeByteContexts = kTwoByteContexts * kByteValues;
// Rows of three-byte contexts handled at once when building the hashed
// table's baseline (keeps the temporary tensor near 128 MB).
constexpr std::int64_t kBaselineChunkRows = 65536;

struct ContextCounts {
  torch::Tensor order1;           // int64 [256 contexts, 256 next bytes]
  torch::Tensor order2;           // int64 [65536, 256]
  torch::Tensor order3;           // int64 [order3_rows, 256]
  torch::Tensor three_byte_seen;  // int64 [16,777,216]: how often each exact three-byte context occurred
  std::int64_t bytes_counted = 0;
};

ContextCounts count_contexts(const ByteFile& english, std::int64_t bytes_to_count, std::int64_t order3_rows);
torch::Tensor smooth(const torch::Tensor& counts, const torch::Tensor& shorter_prediction, double smoothing);
torch::Tensor hashed_table_baseline(const ContextCounts& counts, const torch::Tensor& order2_prediction, std::int64_t order3_rows);
torch::Tensor centered(const torch::Tensor& scores);
torch::Tensor hadamard_rows(std::int64_t width);

}  // namespace

HandSetStartReport apply_hand_set_start(PmmModel& model, const ByteFile& english, std::int64_t bytes_to_count,
                                        double smoothing) {
  ContextMemory context = model->context_memory();
  if (!context) {
    throw std::invalid_argument("the hand-set start needs a context memory (context_memory_rows > 0)");
  }
  const std::int64_t width = model->settings().model_width;
  if (width < kByteValues || (width & (width - 1)) != 0) {
    throw std::invalid_argument("the hand-set start needs model_width to be a power of two of at least 256");
  }
  if (smoothing <= 0.0) {
    throw std::invalid_argument("counting_smoothing must be positive");
  }
  const std::int64_t order3_rows = context->order3_rows();
  const ContextCounts counts = count_contexts(english, bytes_to_count, order3_rows);

  // Each context's prediction leans on the next-shorter context's.
  const torch::Tensor next_byte_totals = counts.order1.sum(0).to(torch::kFloat64);
  const torch::Tensor single_byte = (next_byte_totals + 1.0) / (next_byte_totals.sum() + kByteValues);
  const torch::Tensor order1 = smooth(counts.order1, single_byte.expand({kByteValues, kByteValues}), smoothing);
  const torch::Tensor current_byte_of_pair = torch::arange(kTwoByteContexts, torch::kInt64).remainder(kByteValues);
  const torch::Tensor order1_for_pairs = order1.index_select(0, current_byte_of_pair);
  const torch::Tensor order2 = smooth(counts.order2, order1_for_pairs, smoothing);

  // A hashed row can hold several three-byte contexts, so its baseline is
  // the count-weighted mix of their two-byte predictions.
  const torch::Tensor baseline = hashed_table_baseline(counts, order2, order3_rows);
  const torch::Tensor row_used = counts.order3.sum(1, true) > 0;
  // Rows no counted context reached stay neutral (their table rows are 0);
  // the uniform guess here only keeps the logarithms below finite.
  const torch::Tensor order3 =
      torch::where(row_used, smooth(counts.order3, baseline, smoothing), 1.0 / static_cast<double>(kByteValues));

  // Summed rows give log p(next | three bytes): order 1 gives log p1, order 2
  // adds log p2 - log p1, order 3 adds log p3 - log(baseline).
  const torch::Tensor table1 = centered(order1.log());
  const torch::Tensor table2 = centered(order2.log() - order1_for_pairs.log());
  const torch::Tensor table3 = torch::where(row_used, centered(order3.log() - baseline.clamp_min(1e-300).log()), 0.0);

  // After the final normalization the thinking state has length sqrt(width),
  // so the head's scale is set to bring the typical summed row back to its
  // own length.
  const torch::Tensor summed = centered(order3.log());
  const torch::Tensor row_weights = counts.order3.sum(1).to(torch::kFloat64);
  const double typical_length = ((summed.norm(2, 1) * row_weights).sum() / row_weights.sum()).item<double>();
  const double head_scale = typical_length / std::sqrt(static_cast<double>(width));

  const torch::Tensor pattern = hadamard_rows(width);  // [256, width], orthonormal rows
  torch::NoGradGuard no_gradient;
  const std::vector<torch::Tensor> tables = context->tables();
  tables[0].copy_(table1.to(torch::kFloat32));
  tables[1].copy_(table2.to(torch::kFloat32));
  tables[2].copy_(table3.to(torch::kFloat32));
  context->projection()->weight().copy_(pattern.t());
  model->byte_head()->weight().copy_(pattern * head_scale);

  const torch::Tensor counted = counts.order3.to(torch::kFloat64);
  HandSetStartReport report;
  report.bytes_counted = counts.bytes_counted;
  report.counted_bits_per_byte = -(counted * order3.log2()).sum().item<double>() / counted.sum().item<double>();
  return report;
}

namespace {

ContextCounts count_contexts(const ByteFile& english, std::int64_t bytes_to_count, std::int64_t order3_rows) {
  if (english.size() < kCountingStretchBytes + 1) {
    throw std::invalid_argument("the English file is too small to count");
  }
  const std::int64_t stretch_count = std::max<std::int64_t>(1, bytes_to_count / kCountingStretchBytes);
  const std::int64_t spacing = (english.size() - kCountingStretchBytes - 1) / stretch_count;

  std::vector<std::int64_t> order1(kTwoByteContexts, 0);
  std::vector<std::int32_t> order2(static_cast<std::size_t>(kTwoByteContexts * kByteValues), 0);
  std::vector<std::int32_t> order3(static_cast<std::size_t>(order3_rows * kByteValues), 0);
  std::vector<std::int32_t> three_byte_seen(static_cast<std::size_t>(kThreeByteContexts), 0);
  const std::uint8_t* data = english.data();
  std::int64_t counted = 0;

  for (std::int64_t stretch = 0; stretch < stretch_count; ++stretch) {
    const std::int64_t start = stretch * spacing;
    // Like a training window, each stretch starts with nothing before it.
    std::uint8_t previous = 0;
    std::uint8_t before = 0;
    for (std::int64_t position = start; position < start + kCountingStretchBytes; ++position) {
      const std::uint8_t current = data[position];
      const std::int64_t next = data[position + 1];
      const std::array<std::int64_t, 3> rows = context_rows(current, previous, before, order3_rows);
      ++order1[static_cast<std::size_t>(rows[0] * kByteValues + next)];
      ++order2[static_cast<std::size_t>(rows[1] * kByteValues + next)];
      ++order3[static_cast<std::size_t>(rows[2] * kByteValues + next)];
      ++three_byte_seen[static_cast<std::size_t>(before * kTwoByteContexts + rows[1])];
      before = previous;
      previous = current;
    }
    counted += kCountingStretchBytes;
  }

  ContextCounts counts;
  counts.bytes_counted = counted;
  counts.order1 = torch::tensor(order1, torch::kInt64).view({kByteValues, kByteValues});
  counts.order2 = torch::from_blob(order2.data(), {kTwoByteContexts, kByteValues}, torch::kInt32).to(torch::kInt64);
  counts.order3 = torch::from_blob(order3.data(), {order3_rows, kByteValues}, torch::kInt32).to(torch::kInt64);
  counts.three_byte_seen = torch::from_blob(three_byte_seen.data(), {kThreeByteContexts}, torch::kInt32).to(torch::kInt64);
  return counts;
}

torch::Tensor smooth(const torch::Tensor& counts, const torch::Tensor& shorter_prediction, double smoothing) {
  const torch::Tensor real = counts.to(torch::kFloat64);
  return (real + smoothing * shorter_prediction) / (real.sum(1, true) + smoothing);
}

torch::Tensor hashed_table_baseline(const ContextCounts& counts, const torch::Tensor& order2_prediction, std::int64_t order3_rows) {
  const torch::Tensor contexts = counts.three_byte_seen.nonzero().view({-1});
  torch::Tensor baseline = torch::zeros({order3_rows, kByteValues}, torch::kFloat64);
  for (std::int64_t first = 0; first < contexts.size(0); first += kBaselineChunkRows) {
    const torch::Tensor chunk = contexts.slice(0, first, std::min(first + kBaselineChunkRows, contexts.size(0)));
    const torch::Tensor seen = counts.three_byte_seen.index_select(0, chunk).to(torch::kFloat64);
    const torch::Tensor pairs = chunk.remainder(kTwoByteContexts);
    // context_rows() gives each three-byte context's row, the same way the model does.
    torch::Tensor hashed = torch::empty_like(chunk);
    auto chunk_values = chunk.accessor<std::int64_t, 1>();
    auto hashed_values = hashed.accessor<std::int64_t, 1>();
    for (std::int64_t index = 0; index < chunk.size(0); ++index) {
      const std::int64_t context = chunk_values[index];
      const auto row = context_rows(static_cast<std::uint8_t>(context % kByteValues),
                                    static_cast<std::uint8_t>((context / kByteValues) % kByteValues),
                                    static_cast<std::uint8_t>(context / kTwoByteContexts), order3_rows);
      hashed_values[index] = row[2];
    }
    baseline.index_add_(0, hashed, order2_prediction.index_select(0, pairs) * seen.unsqueeze(1));
  }
  const torch::Tensor totals = baseline.sum(1, true);
  return torch::where(totals > 0, baseline / totals.clamp_min(1e-300), 0.0);
}

torch::Tensor centered(const torch::Tensor& scores) { return scores - scores.mean(1, true); }

torch::Tensor hadamard_rows(std::int64_t width) {
  torch::Tensor matrix = torch::ones({1, 1}, torch::kFloat32);
  while (matrix.size(0) < width) {
    matrix = torch::cat({torch::cat({matrix, matrix}, 1), torch::cat({matrix, -matrix}, 1)}, 0);
  }
  return matrix.slice(0, 0, kByteValues) / std::sqrt(static_cast<double>(width));
}

}  // namespace

}  // namespace localmind
