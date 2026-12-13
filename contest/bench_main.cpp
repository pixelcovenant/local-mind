// The contest bench: every design learns from the same English text for the
// same CPU time, then is scored on the same held-back text with learning
// off. Prints one result line and optionally appends it to a CSV file.
//
// Usage:
//   contest_bench <design> [--train-seconds S] [--validation-bytes N]
//                 [--train-file F] [--validation-file F] [--work-folder D]
//                 [--ram-limit-megabytes M] [--seed N] [--results F]
//   contest_bench --list

#include <sys/resource.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "contest/predictor.h"

namespace {

using localmind::contest::ByteProbabilities;
using localmind::contest::DesignSettings;
using localmind::contest::Predictor;

constexpr double kDefaultTrainSeconds = 600.0;
constexpr std::size_t kDefaultValidationBytes = 2 * 1024 * 1024;
constexpr std::size_t kDefaultRamLimitMegabytes = 2048;
constexpr std::size_t kBytesPerMegabyte = 1024 * 1024;
constexpr std::size_t kReadChunkBytes = 1 << 20;
// Checking the clock every byte would cost more than some designs' steps.
constexpr std::size_t kClockCheckEveryBytes = 4096;
constexpr double kProbabilitySumTolerance = 1e-6;
constexpr std::size_t kKilobytesPerMegabyte = 1024;

struct Options {
  std::string design;
  double train_seconds = kDefaultTrainSeconds;
  std::size_t validation_bytes = kDefaultValidationBytes;
  std::string train_file = "data/prepared/english_train.bin";
  std::string validation_file = "data/prepared/english_validation.bin";
  std::string work_folder = "data/contest/work";
  std::size_t ram_limit_megabytes = kDefaultRamLimitMegabytes;
  std::uint64_t seed = 1;
  std::string results_file;
};

struct PhaseResult {
  std::size_t bytes = 0;
  double bits = 0.0;
  double cpu_seconds = 0.0;
};

Options parse_options(int argument_count, char** arguments);
PhaseResult run_phase(Predictor& predictor, const std::string& path, bool learning, double cpu_seconds_limit,
                      std::size_t byte_limit);
double process_cpu_seconds();
double peak_ram_megabytes();
void check_probabilities(const ByteProbabilities& probabilities);
void append_result(const Options& options, const PhaseResult& train, const PhaseResult& validation,
                   std::size_t learned_bytes, double peak_megabytes);

}  // namespace

int main(int argument_count, char** arguments) {
  try {
    if (argument_count == 2 && std::string(arguments[1]) == "--list") {
      for (const auto& entry : localmind::contest::registered_designs()) {
        std::printf("%s\n", entry.first.c_str());
      }
      return 0;
    }
    const Options options = parse_options(argument_count, arguments);
    const auto found = localmind::contest::registered_designs().find(options.design);
    if (found == localmind::contest::registered_designs().end()) {
      throw std::invalid_argument("no design named " + options.design + " (try --list)");
    }
    std::filesystem::remove_all(options.work_folder);
    std::filesystem::create_directories(options.work_folder);
    DesignSettings settings;
    settings.work_folder = options.work_folder;
    settings.ram_limit_bytes = options.ram_limit_megabytes * kBytesPerMegabyte;
    settings.seed = options.seed;
    std::unique_ptr<Predictor> predictor = found->second(settings);

    const PhaseResult train = run_phase(*predictor, options.train_file, true, options.train_seconds, 0);
    const PhaseResult validation = run_phase(*predictor, options.validation_file, false, 0.0, options.validation_bytes);
    const double peak_megabytes = peak_ram_megabytes();
    const std::size_t learned_bytes = predictor->learned_bytes();

    std::printf("%s: held-back %.4f bits/byte | while learning %.4f bits/byte over %.1f MB in %.0f s | "
                "%.1f KB/s held-back | peak RAM %.0f MB | learned state %.1f MB%s\n",
                options.design.c_str(), validation.bits / static_cast<double>(validation.bytes),
                train.bits / static_cast<double>(train.bytes), static_cast<double>(train.bytes) / 1e6,
                train.cpu_seconds, static_cast<double>(validation.bytes) / validation.cpu_seconds / 1e3,
                peak_megabytes, static_cast<double>(learned_bytes) / 1e6,
                peak_megabytes > static_cast<double>(options.ram_limit_megabytes) ? " | OVER THE RAM LIMIT" : "");
    if (!options.results_file.empty()) {
      append_result(options, train, validation, learned_bytes, peak_megabytes);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "contest_bench: %s\n", error.what());
    return 1;
  }
}

namespace {

Options parse_options(int argument_count, char** arguments) {
  if (argument_count < 2) {
    throw std::invalid_argument("usage: contest_bench <design> [options] (see bench_main.cpp)");
  }
  Options options;
  options.design = arguments[1];
  for (int index = 2; index < argument_count; index += 2) {
    const std::string name = arguments[index];
    if (index + 1 >= argument_count) {
      throw std::invalid_argument("missing value for " + name);
    }
    const std::string value = arguments[index + 1];
    if (name == "--train-seconds") {
      options.train_seconds = std::stod(value);
    } else if (name == "--validation-bytes") {
      options.validation_bytes = std::stoull(value);
    } else if (name == "--train-file") {
      options.train_file = value;
    } else if (name == "--validation-file") {
      options.validation_file = value;
    } else if (name == "--work-folder") {
      options.work_folder = value;
    } else if (name == "--ram-limit-megabytes") {
      options.ram_limit_megabytes = std::stoull(value);
    } else if (name == "--seed") {
      options.seed = std::stoull(value);
    } else if (name == "--results") {
      options.results_file = value;
    } else {
      throw std::invalid_argument("unknown option " + name);
    }
  }
  return options;
}

// Feeds a file through the design byte by byte. Stops at the end of the
// file, after byte_limit bytes (if not zero) or after cpu_seconds_limit of
// this process's CPU time (if not zero).
PhaseResult run_phase(Predictor& predictor, const std::string& path, bool learning, double cpu_seconds_limit,
                      std::size_t byte_limit) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
  }
  PhaseResult result;
  const double start = process_cpu_seconds();
  std::vector<char> chunk(kReadChunkBytes);
  ByteProbabilities probabilities{};
  while (true) {
    file.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const std::size_t got = static_cast<std::size_t>(file.gcount());
    if (got == 0) {
      break;
    }
    for (std::size_t index = 0; index < got; ++index) {
      const auto actual = static_cast<std::uint8_t>(chunk[index]);
      predictor.predict(probabilities);
      check_probabilities(probabilities);
      result.bits -= std::log2(probabilities[actual]);
      predictor.advance(actual, learning);
      ++result.bytes;
      if (byte_limit != 0 && result.bytes >= byte_limit) {
        result.cpu_seconds = process_cpu_seconds() - start;
        return result;
      }
      if (cpu_seconds_limit > 0.0 && result.bytes % kClockCheckEveryBytes == 0 &&
          process_cpu_seconds() - start >= cpu_seconds_limit) {
        result.cpu_seconds = process_cpu_seconds() - start;
        return result;
      }
    }
  }
  result.cpu_seconds = process_cpu_seconds() - start;
  return result;
}

double process_cpu_seconds() {
  timespec now{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
  return static_cast<double>(now.tv_sec) + static_cast<double>(now.tv_nsec) / 1e9;
}

double peak_ram_megabytes() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return static_cast<double>(usage.ru_maxrss) / static_cast<double>(kKilobytesPerMegabyte);
}

void check_probabilities(const ByteProbabilities& probabilities) {
  double sum = 0.0;
  for (const double probability : probabilities) {
    if (!(probability > 0.0)) {
      throw std::runtime_error("a design gave a byte zero, negative or invalid probability");
    }
    sum += probability;
  }
  if (std::fabs(sum - 1.0) > kProbabilitySumTolerance) {
    throw std::runtime_error("a design's probabilities add up to " + std::to_string(sum) + ", not 1");
  }
}

void append_result(const Options& options, const PhaseResult& train, const PhaseResult& validation,
                   std::size_t learned_bytes, double peak_megabytes) {
  const bool new_file = !std::filesystem::exists(options.results_file);
  std::ofstream file(options.results_file, std::ios::app);
  if (!file) {
    throw std::runtime_error("cannot write " + options.results_file);
  }
  if (new_file) {
    file << "design,seed,train_seconds,train_megabytes,learning_bits_per_byte,heldback_bits_per_byte,"
            "heldback_kilobytes_per_second,peak_ram_megabytes,learned_megabytes\n";
  }
  file << options.design << "," << options.seed << "," << train.cpu_seconds << ","
       << static_cast<double>(train.bytes) / 1e6 << "," << train.bits / static_cast<double>(train.bytes) << ","
       << validation.bits / static_cast<double>(validation.bytes) << ","
       << static_cast<double>(validation.bytes) / validation.cpu_seconds / 1e3 << "," << peak_megabytes << ","
       << static_cast<double>(learned_bytes) / 1e6 << "\n";
}

}  // namespace

namespace localmind::contest {

std::map<std::string, DesignFactory>& registered_designs() {
  static std::map<std::string, DesignFactory> designs;
  return designs;
}

}  // namespace localmind::contest
