#include "mind/cpu_math.h"

#include <immintrin.h>

#include <stdexcept>

namespace localmind {

namespace {

constexpr std::int64_t kFloatsPerVector = 8;
// About a third of a millisecond of spinning (a pause is ~65 cycles on Zen 2):
// longer than the gaps inside one byte, much shorter than a pause between replies.
constexpr int kSpinRounds = 20000;

template <typename Condition>
bool spin_until(Condition condition) {
  for (int round = 0; round < kSpinRounds; ++round) {
    if (condition()) {
      return true;
    }
    _mm_pause();
  }
  return false;
}

bool cpu_has_avx2_and_fma() {
  static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return has;
}

__attribute__((target("avx2,fma"))) inline float dot_product_avx2(const float* first, const float* second, std::int64_t length) {
  __m256 sums[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
  std::int64_t index = 0;
  for (; index + 2 * kFloatsPerVector <= length; index += 2 * kFloatsPerVector) {
    sums[0] = _mm256_fmadd_ps(_mm256_loadu_ps(first + index), _mm256_loadu_ps(second + index), sums[0]);
    sums[1] = _mm256_fmadd_ps(_mm256_loadu_ps(first + index + kFloatsPerVector),
                              _mm256_loadu_ps(second + index + kFloatsPerVector), sums[1]);
  }
  const __m256 total = _mm256_add_ps(sums[0], sums[1]);
  const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
  const __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
  float sum = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
  for (; index < length; ++index) {
    sum += first[index] * second[index];
  }
  return sum;
}

__attribute__((target("avx2,fma"))) inline void add_scaled_avx2(float* target, const float* source, float weight, std::int64_t length) {
  const __m256 weights = _mm256_set1_ps(weight);
  std::int64_t index = 0;
  for (; index + kFloatsPerVector <= length; index += kFloatsPerVector) {
    _mm256_storeu_ps(target + index, _mm256_fmadd_ps(weights, _mm256_loadu_ps(source + index), _mm256_loadu_ps(target + index)));
  }
  for (; index < length; ++index) {
    target[index] += weight * source[index];
  }
}

__attribute__((target("avx2,fma"))) void multiply_rows_by_vector_avx2(const float* matrix, std::int64_t rows,
                                                                     std::int64_t columns, const float* vector, float* output) {
  for (std::int64_t row = 0; row < rows; ++row) {
    output[row] = dot_product_avx2(matrix + row * columns, vector, columns);
  }
}

__attribute__((target("avx2,fma"))) void add_weighted_rows_avx2(const float* rows, std::int64_t row_count, std::int64_t columns,
                                                               const float* weights, float* output) {
  for (std::int64_t row = 0; row < row_count; ++row) {
    add_scaled_avx2(output, rows + row * columns, weights[row], columns);
  }
}

}  // namespace

void multiply_rows_by_vector(const float* matrix, std::int64_t rows, std::int64_t columns, const float* vector,
                             float* output) {
  if (cpu_has_avx2_and_fma()) {
    multiply_rows_by_vector_avx2(matrix, rows, columns, vector, output);
    return;
  }
  for (std::int64_t row = 0; row < rows; ++row) {
    output[row] = dot_product(matrix + row * columns, vector, columns);
  }
}

void add_weighted_rows(const float* rows, std::int64_t row_count, std::int64_t columns, const float* weights, float* output) {
  if (cpu_has_avx2_and_fma()) {
    add_weighted_rows_avx2(rows, row_count, columns, weights, output);
    return;
  }
  for (std::int64_t row = 0; row < row_count; ++row) {
    add_scaled(output, rows + row * columns, weights[row], columns);
  }
}

float dot_product(const float* first, const float* second, std::int64_t length) {
  if (cpu_has_avx2_and_fma()) {
    return dot_product_avx2(first, second, length);
  }
  float sum = 0.0F;
  for (std::int64_t index = 0; index < length; ++index) {
    sum += first[index] * second[index];
  }
  return sum;
}

void add_scaled(float* target, const float* source, float weight, std::int64_t length) {
  if (cpu_has_avx2_and_fma()) {
    add_scaled_avx2(target, source, weight, length);
    return;
  }
  for (std::int64_t index = 0; index < length; ++index) {
    target[index] += weight * source[index];
  }
}

CpuWorkers::CpuWorkers(int thread_count) {
  if (thread_count < 1) {
    throw std::invalid_argument("chat needs at least one thread");
  }
  for (int part = 1; part < thread_count; ++part) {
    threads_.emplace_back([this, part] { worker_loop(part); });
  }
}

CpuWorkers::~CpuWorkers() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stopping_.store(true);
  }
  start_signal_.notify_all();
  for (std::thread& thread : threads_) {
    thread.join();
  }
}

void CpuWorkers::split(std::int64_t count, const std::function<void(std::int64_t, std::int64_t)>& work) {
  if (threads_.empty()) {
    work(0, count);
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    work_ = &work;
    count_ = count;
    first_error_ = nullptr;
    parts_remaining_.store(static_cast<int>(threads_.size()));
    generation_.fetch_add(1, std::memory_order_release);
  }
  start_signal_.notify_all();
  run_part(0);
  const auto all_done = [this] { return parts_remaining_.load(std::memory_order_acquire) == 0; };
  if (!spin_until(all_done)) {
    std::unique_lock<std::mutex> lock(mutex_);
    done_signal_.wait(lock, all_done);
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  work_ = nullptr;
  if (first_error_) {
    std::rethrow_exception(first_error_);
  }
}

void CpuWorkers::run_part(int part) {
  const std::int64_t parts = thread_count();
  const std::int64_t first = count_ * part / parts;
  const std::int64_t last = count_ * (part + 1) / parts;
  try {
    (*work_)(first, last);
  } catch (...) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!first_error_) {
      first_error_ = std::current_exception();
    }
  }
}

void CpuWorkers::worker_loop(int part) {
  std::uint64_t seen_generation = 0;
  const auto has_news = [&] {
    return stopping_.load(std::memory_order_acquire) || generation_.load(std::memory_order_acquire) != seen_generation;
  };
  while (true) {
    if (!spin_until(has_news)) {
      std::unique_lock<std::mutex> lock(mutex_);
      start_signal_.wait(lock, has_news);
    }
    if (stopping_.load()) {
      return;
    }
    seen_generation = generation_.load(std::memory_order_acquire);
    run_part(part);
    if (parts_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      const std::lock_guard<std::mutex> lock(mutex_);
      done_signal_.notify_one();
    }
  }
}

}  // namespace localmind
