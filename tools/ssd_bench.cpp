// SSD benchmark for the Paged Memory Model (PMM).
//
// Measures what the PMM speed budget depends on (outline PART 4, SPEED
// BUDGET): the latency of single 4 KB page reads, how many reads the drive
// serves with many in flight, and the time of one simulated PMM step, which
// is several rounds ("layers") of several page reads that all start
// together, where each round waits for the previous one.
//
// Reads use O_DIRECT so the operating system's file cache cannot hide the
// drive's real speed.

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "tools/latency_stats.h"

namespace {

constexpr std::size_t kPageBytes = 4096;
constexpr std::size_t kFillBlockBytes = 1024 * 1024;
constexpr std::uint64_t kBytesPerGibibyte = 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kRandomSeed = 20261212;

struct BenchSettings {
  std::string file_path = "data/bench/pages.bin";
  std::uint64_t file_gibibytes = 8;
  int seconds_per_test = 10;
  int layers_per_step = 12;
  int pages_per_layer = 16;
  std::vector<int> parallel_thread_counts = {4, 16, 64};
};

struct FreeDeleter {
  void operator()(void* pointer) const { std::free(pointer); }
};
using AlignedBuffer = std::unique_ptr<std::byte, FreeDeleter>;

[[noreturn]] void throw_errno(const std::string& what) {
  throw std::system_error(errno, std::generic_category(), what);
}

AlignedBuffer make_aligned_buffer(std::size_t size_bytes) {
  void* memory = std::aligned_alloc(kPageBytes, size_bytes);
  if (memory == nullptr) {
    throw std::bad_alloc();
  }
  return AlignedBuffer(static_cast<std::byte*>(memory));
}

class FileHandle {
 public:
  FileHandle(const std::string& path, int flags, mode_t mode = 0644) {
    descriptor_ = ::open(path.c_str(), flags, mode);
    if (descriptor_ < 0) {
      throw_errno("open " + path);
    }
  }
  ~FileHandle() { ::close(descriptor_); }
  FileHandle(const FileHandle&) = delete;
  FileHandle& operator=(const FileHandle&) = delete;
  int get() const { return descriptor_; }

 private:
  int descriptor_ = -1;
};

std::uint64_t file_size_bytes(const std::string& path) {
  FileHandle file(path, O_RDONLY);
  const off_t size = ::lseek(file.get(), 0, SEEK_END);
  if (size < 0) {
    throw_errno("lseek " + path);
  }
  return static_cast<std::uint64_t>(size);
}

bool file_exists(const std::string& path) { return ::access(path.c_str(), F_OK) == 0; }

// Writes the test file once with random bytes. Random content matters: some
// drives compress or skip all-zero data, which would make reads look faster.
void create_test_file(const std::string& path, std::uint64_t size_bytes) {
  std::printf("Creating %s (%.1f GiB), written once...\n", path.c_str(),
              static_cast<double>(size_bytes) / static_cast<double>(kBytesPerGibibyte));
  FileHandle file(path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT);
  AlignedBuffer block = make_aligned_buffer(kFillBlockBytes);
  std::mt19937_64 generator(kRandomSeed);
  auto* words = reinterpret_cast<std::uint64_t*>(block.get());
  const std::size_t words_per_block = kFillBlockBytes / sizeof(std::uint64_t);

  for (std::uint64_t written = 0; written < size_bytes; written += kFillBlockBytes) {
    for (std::size_t index = 0; index < words_per_block; ++index) {
      words[index] = generator();
    }
    const ssize_t result = ::write(file.get(), block.get(), kFillBlockBytes);
    if (result != static_cast<ssize_t>(kFillBlockBytes)) {
      throw_errno("write " + path);
    }
  }
  if (::fsync(file.get()) != 0) {
    throw_errno("fsync " + path);
  }
}

void ensure_test_file(const std::string& path, std::uint64_t size_bytes) {
  if (file_exists(path) && file_size_bytes(path) == size_bytes) {
    std::printf("Reusing %s\n", path.c_str());
    return;
  }
  create_test_file(path, size_bytes);
}

// Everything a reading thread needs, opened before the thread starts, so a
// failure to open or allocate is reported by the main thread instead of
// aborting the program (or leaving other threads waiting at a barrier).
struct ReaderResources {
  std::unique_ptr<FileHandle> file;
  AlignedBuffer buffer;
  std::mt19937_64 generator;
};

std::vector<ReaderResources> open_readers(const std::string& path, int reader_count, std::uint64_t seed_offset) {
  std::vector<ReaderResources> readers;
  for (int index = 0; index < reader_count; ++index) {
    ReaderResources reader;
    reader.file = std::make_unique<FileHandle>(path, O_RDONLY | O_DIRECT);
    reader.buffer = make_aligned_buffer(kPageBytes);
    reader.generator.seed(kRandomSeed + seed_offset + static_cast<std::uint64_t>(index));
    readers.push_back(std::move(reader));
  }
  return readers;
}

void throw_first_error(const std::vector<std::string>& errors, const char* test_name) {
  for (const auto& error : errors) {
    if (!error.empty()) {
      throw std::runtime_error(std::string(test_name) + " reader failed: " + error);
    }
  }
}

// Reads one random page and returns how long it took in nanoseconds.
std::int64_t read_random_page(int descriptor, std::byte* buffer, std::uint64_t page_count,
                              std::mt19937_64& generator) {
  std::uniform_int_distribution<std::uint64_t> pick_page(0, page_count - 1);
  const auto offset = static_cast<off_t>(pick_page(generator) * kPageBytes);
  const auto start = std::chrono::steady_clock::now();
  const ssize_t result = ::pread(descriptor, buffer, kPageBytes, offset);
  const auto end = std::chrono::steady_clock::now();
  if (result != static_cast<ssize_t>(kPageBytes)) {
    throw_errno("pread");
  }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

void print_summary(const char* label, const localmind::LatencySummary& summary, double seconds) {
  const double reads_per_second = static_cast<double>(summary.sample_count) / seconds;
  std::printf("  %-28s %9.0f reads/s  mean %7.1f us  median %7.1f us  p99 %7.1f us  max %8.1f us\n",
              label, reads_per_second, summary.mean_microseconds, summary.median_microseconds,
              summary.p99_microseconds, summary.max_microseconds);
}

// Each thread keeps one read in flight, so thread_count reads are in flight.
void measure_parallel_reads(const BenchSettings& settings, std::uint64_t page_count, int thread_count) {
  std::vector<ReaderResources> readers = open_readers(settings.file_path, thread_count, 0);
  std::vector<std::vector<std::int64_t>> samples_per_thread(static_cast<std::size_t>(thread_count));
  std::vector<std::string> thread_errors(static_cast<std::size_t>(thread_count));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(settings.seconds_per_test);
  std::vector<std::thread> threads;

  for (int thread_index = 0; thread_index < thread_count; ++thread_index) {
    threads.emplace_back([&, thread_index] {
      const auto slot = static_cast<std::size_t>(thread_index);
      ReaderResources& reader = readers[slot];
      try {
        while (std::chrono::steady_clock::now() < deadline) {
          samples_per_thread[slot].push_back(
              read_random_page(reader.file->get(), reader.buffer.get(), page_count, reader.generator));
        }
      } catch (const std::exception& error) {
        thread_errors[slot] = error.what();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  throw_first_error(thread_errors, "parallel read");

  std::vector<std::int64_t> all_samples;
  for (const auto& samples : samples_per_thread) {
    all_samples.insert(all_samples.end(), samples.begin(), samples.end());
  }
  const std::string label = std::to_string(thread_count) + " reads in flight";
  print_summary(label.c_str(), localmind::summarize_latencies(all_samples),
                static_cast<double>(settings.seconds_per_test));
}

// One simulated PMM step: layers_per_step rounds; in each round
// pages_per_layer workers each read one random page, and the next round
// starts only when all reads of this round are done.
void measure_pmm_steps(const BenchSettings& settings, std::uint64_t page_count) {
  const int worker_count = settings.pages_per_layer;
  std::vector<ReaderResources> readers = open_readers(settings.file_path, worker_count, 1000);
  // Workers plus the coordinating thread meet at the barrier twice per round.
  std::barrier round_barrier(worker_count + 1);
  std::atomic<bool> stop_requested = false;
  std::vector<std::thread> workers;
  std::vector<std::string> worker_errors(static_cast<std::size_t>(worker_count));

  for (int worker_index = 0; worker_index < worker_count; ++worker_index) {
    workers.emplace_back([&, worker_index] {
      const auto slot = static_cast<std::size_t>(worker_index);
      ReaderResources& reader = readers[slot];
      while (true) {
        round_barrier.arrive_and_wait();
        if (stop_requested.load()) {
          return;
        }
        // A failed read is recorded, and the worker keeps meeting the
        // barrier so the other threads are never left waiting.
        try {
          read_random_page(reader.file->get(), reader.buffer.get(), page_count, reader.generator);
        } catch (const std::exception& error) {
          worker_errors[slot] = error.what();
        }
        round_barrier.arrive_and_wait();
      }
    });
  }

  std::vector<std::int64_t> step_times;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(settings.seconds_per_test);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto step_start = std::chrono::steady_clock::now();
    for (int layer = 0; layer < settings.layers_per_step; ++layer) {
      round_barrier.arrive_and_wait();  // start the round
      round_barrier.arrive_and_wait();  // wait for all reads of the round
    }
    const auto step_end = std::chrono::steady_clock::now();
    step_times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(step_end - step_start).count());
  }
  stop_requested.store(true);
  round_barrier.arrive_and_wait();
  for (auto& worker : workers) {
    worker.join();
  }
  throw_first_error(worker_errors, "PMM step");

  const localmind::LatencySummary summary = localmind::summarize_latencies(step_times);
  const double steps_per_second = static_cast<double>(summary.sample_count) /
                                  static_cast<double>(settings.seconds_per_test);
  std::printf("  %d layers x %d pages per step, every read from the SSD (no cache):\n",
              settings.layers_per_step, settings.pages_per_layer);
  std::printf("  %9.0f steps/s  mean %7.1f us  median %7.1f us  p99 %7.1f us  max %8.1f us\n",
              steps_per_second, summary.mean_microseconds, summary.median_microseconds,
              summary.p99_microseconds, summary.max_microseconds);
  std::printf("  At one step per word, reading alone allows about %.0f words/s.\n", steps_per_second);
}

void measure_single_reads(const BenchSettings& settings, std::uint64_t page_count) {
  FileHandle file(settings.file_path, O_RDONLY | O_DIRECT);
  AlignedBuffer buffer = make_aligned_buffer(kPageBytes);
  std::mt19937_64 generator(kRandomSeed);
  std::vector<std::int64_t> samples;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(settings.seconds_per_test);
  while (std::chrono::steady_clock::now() < deadline) {
    samples.push_back(read_random_page(file.get(), buffer.get(), page_count, generator));
  }
  print_summary("1 read in flight", localmind::summarize_latencies(samples),
                static_cast<double>(settings.seconds_per_test));
}

int parse_positive_integer(const char* text, const char* option) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0 || value > 1'000'000) {
    throw std::invalid_argument(std::string("bad value for ") + option + ": " + text);
  }
  return static_cast<int>(value);
}

BenchSettings parse_settings(int argument_count, char** arguments) {
  BenchSettings settings;
  for (int index = 1; index < argument_count; ++index) {
    const std::string option = arguments[index];
    if (index + 1 >= argument_count) {
      throw std::invalid_argument("missing value for " + option);
    }
    const char* value = arguments[++index];
    if (option == "--file") {
      settings.file_path = value;
    } else if (option == "--gib") {
      settings.file_gibibytes = static_cast<std::uint64_t>(parse_positive_integer(value, "--gib"));
    } else if (option == "--seconds") {
      settings.seconds_per_test = parse_positive_integer(value, "--seconds");
    } else if (option == "--layers") {
      settings.layers_per_step = parse_positive_integer(value, "--layers");
    } else if (option == "--pages") {
      settings.pages_per_layer = parse_positive_integer(value, "--pages");
    } else {
      throw std::invalid_argument("unknown option " + option);
    }
  }
  return settings;
}

}  // namespace

int main(int argument_count, char** arguments) {
  try {
    const BenchSettings settings = parse_settings(argument_count, arguments);
    const std::uint64_t size_bytes = settings.file_gibibytes * kBytesPerGibibyte;
    ensure_test_file(settings.file_path, size_bytes);
    const std::uint64_t page_count = size_bytes / kPageBytes;

    std::printf("\nRandom 4 KiB page reads, %d s per test:\n", settings.seconds_per_test);
    measure_single_reads(settings, page_count);
    for (const int thread_count : settings.parallel_thread_counts) {
      measure_parallel_reads(settings, page_count, thread_count);
    }
    std::printf("\nSimulated PMM steps, %d s:\n", settings.seconds_per_test);
    measure_pmm_steps(settings, page_count);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ssd_bench: %s\n", error.what());
    std::fprintf(stderr, "Usage: ssd_bench [--file path] [--gib n] [--seconds n] [--layers n] [--pages n]\n");
    return 1;
  }
}
