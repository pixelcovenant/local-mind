#pragma once

#include <cstdint>
#include <vector>

namespace localmind {

struct LatencySummary {
  std::size_t sample_count = 0;
  double mean_microseconds = 0.0;
  double median_microseconds = 0.0;
  double p99_microseconds = 0.0;
  double max_microseconds = 0.0;
};

// Summarizes latency samples given in nanoseconds. The input is taken by
// value because it has to be sorted.
LatencySummary summarize_latencies(std::vector<std::int64_t> samples_nanoseconds);

// Nearest-rank percentile of an already sorted list. percent is 0 to 100.
std::int64_t percentile_of_sorted(const std::vector<std::int64_t>& sorted_samples, double percent);

}  // namespace localmind
