#include "tools/latency_stats.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace localmind {

namespace {

constexpr double kNanosecondsPerMicrosecond = 1000.0;

double to_microseconds(std::int64_t nanoseconds) {
  return static_cast<double>(nanoseconds) / kNanosecondsPerMicrosecond;
}

}  // namespace

LatencySummary summarize_latencies(std::vector<std::int64_t> samples_nanoseconds) {
  LatencySummary summary;
  if (samples_nanoseconds.empty()) {
    return summary;
  }
  std::sort(samples_nanoseconds.begin(), samples_nanoseconds.end());

  double total_nanoseconds = 0.0;
  for (const std::int64_t sample : samples_nanoseconds) {
    total_nanoseconds += static_cast<double>(sample);
  }

  summary.sample_count = samples_nanoseconds.size();
  summary.mean_microseconds =
      total_nanoseconds / static_cast<double>(samples_nanoseconds.size()) / kNanosecondsPerMicrosecond;
  summary.median_microseconds = to_microseconds(percentile_of_sorted(samples_nanoseconds, 50.0));
  summary.p99_microseconds = to_microseconds(percentile_of_sorted(samples_nanoseconds, 99.0));
  summary.max_microseconds = to_microseconds(samples_nanoseconds.back());
  return summary;
}

std::int64_t percentile_of_sorted(const std::vector<std::int64_t>& sorted_samples, double percent) {
  if (sorted_samples.empty()) {
    throw std::invalid_argument("percentile_of_sorted: no samples");
  }
  if (percent < 0.0 || percent > 100.0) {
    throw std::invalid_argument("percentile_of_sorted: percent must be 0 to 100");
  }
  // Nearest-rank method: the smallest sample with at least percent% of
  // samples at or below it.
  const double rank = std::ceil(percent / 100.0 * static_cast<double>(sorted_samples.size()));
  std::size_t index = 0;
  if (rank > 1.0) {
    index = static_cast<std::size_t>(rank) - 1;
  }
  return sorted_samples[index];
}

}  // namespace localmind
