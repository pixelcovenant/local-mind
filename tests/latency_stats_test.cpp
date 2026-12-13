#include <cstdint>
#include <stdexcept>
#include <vector>

#include "tests/check.h"
#include "tools/latency_stats.h"

LM_TEST(percentile_uses_nearest_rank) {
  const std::vector<std::int64_t> sorted = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
  LM_CHECK(localmind::percentile_of_sorted(sorted, 50.0) == 50);
  LM_CHECK(localmind::percentile_of_sorted(sorted, 99.0) == 100);
  LM_CHECK(localmind::percentile_of_sorted(sorted, 0.0) == 10);
  LM_CHECK(localmind::percentile_of_sorted(sorted, 100.0) == 100);
}

LM_TEST(percentile_rejects_bad_input) {
  bool empty_rejected = false;
  try {
    localmind::percentile_of_sorted({}, 50.0);
  } catch (const std::invalid_argument&) {
    empty_rejected = true;
  }
  LM_CHECK(empty_rejected);

  bool out_of_range_rejected = false;
  try {
    localmind::percentile_of_sorted({1, 2, 3}, 101.0);
  } catch (const std::invalid_argument&) {
    out_of_range_rejected = true;
  }
  LM_CHECK(out_of_range_rejected);
}

LM_TEST(summary_of_unsorted_samples) {
  // 1,000 ns to 100,000 ns in descending order, so the summary must sort.
  std::vector<std::int64_t> samples;
  for (std::int64_t value = 100; value >= 1; --value) {
    samples.push_back(value * 1000);
  }
  const localmind::LatencySummary summary = localmind::summarize_latencies(samples);
  LM_CHECK(summary.sample_count == 100);
  LM_CHECK(summary.median_microseconds == 50.0);
  LM_CHECK(summary.p99_microseconds == 99.0);
  LM_CHECK(summary.max_microseconds == 100.0);
  LM_CHECK(summary.mean_microseconds == 50.5);
}

LM_TEST(summary_of_no_samples_is_empty) {
  const localmind::LatencySummary summary = localmind::summarize_latencies({});
  LM_CHECK(summary.sample_count == 0);
}
