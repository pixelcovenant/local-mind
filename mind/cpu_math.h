#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace localmind {

// Small vector loops for chat on the CPU, with AVX2 versions where the CPU
// has them (checked at run time) and plain versions otherwise.
float dot_product(const float* first, const float* second, std::int64_t length);
// target[i] += weight * source[i]
void add_scaled(float* target, const float* source, float weight, std::int64_t length);
// output[row] = dot_product(matrix[row], vector) for a row-major [rows][columns] matrix.
void multiply_rows_by_vector(const float* matrix, std::int64_t rows, std::int64_t columns, const float* vector,
                             float* output);
// output[column] += sum over rows of weights[row] * rows[row][column].
void add_weighted_rows(const float* rows, std::int64_t row_count, std::int64_t columns, const float* weights, float* output);

// A fixed set of CPU threads for chat. split() divides a range into one
// part per thread (the calling thread takes the first part) and returns
// when every part is done. An error in any part is passed to the caller.
// A byte of chat hands out about 45 small jobs, so threads first wait by
// spinning for a short time (waking a sleeping thread takes tens of
// microseconds) and only then sleep, so they use no CPU between replies.
class CpuWorkers {
 public:
  // thread_count includes the calling thread; 1 means no extra threads.
  explicit CpuWorkers(int thread_count);
  ~CpuWorkers();
  CpuWorkers(const CpuWorkers&) = delete;
  CpuWorkers& operator=(const CpuWorkers&) = delete;

  void split(std::int64_t count, const std::function<void(std::int64_t first, std::int64_t last)>& work);
  int thread_count() const { return static_cast<int>(threads_.size()) + 1; }

 private:
  void worker_loop(int part);
  void run_part(int part);

  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable start_signal_;
  std::condition_variable done_signal_;
  const std::function<void(std::int64_t, std::int64_t)>* work_ = nullptr;
  std::int64_t count_ = 0;
  std::atomic<std::uint64_t> generation_ = 0;
  std::atomic<int> parts_remaining_ = 0;
  std::atomic<bool> stopping_ = false;
  std::exception_ptr first_error_;
};

}  // namespace localmind
