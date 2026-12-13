#include "monitor/run_status.h"

#include <sstream>
#include <stdexcept>

namespace localmind {

namespace {

constexpr double kKilobytesPerGigabyte = 1024.0 * 1024.0;
constexpr double kMegabytesPerGigabyte = 1024.0;
constexpr std::size_t kTrainingLogColumns = 9;
constexpr const char* kSampleHeadingMark = "=== ";
constexpr const char* kKeptMark = ": kept";
constexpr const char* kDroppedMark = ": dropped";
constexpr const char* kFinishedMark = "Kept ";

std::vector<std::string> split(const std::string& text, char separator) {
  std::vector<std::string> parts;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, separator)) {
    parts.push_back(part);
  }
  return parts;
}

std::string trim(const std::string& text) {
  const std::size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const std::size_t last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

// Whole-string number parsing: a half-written value is not a number.
std::optional<double> parse_number(const std::string& text) {
  const std::string trimmed = trim(text);
  if (trimmed.empty()) {
    return std::nullopt;
  }
  try {
    std::size_t used = 0;
    const double value = std::stod(trimmed, &used);
    if (used != trimmed.size()) {
      return std::nullopt;
    }
    return value;
  } catch (const std::logic_error&) {
    return std::nullopt;
  }
}

bool starts_with(const std::string& text, const std::string& prefix) { return text.rfind(prefix, 0) == 0; }

}  // namespace

std::vector<EvaluationRow> parse_training_log(const std::string& csv_text) {
  std::vector<EvaluationRow> rows;
  const std::vector<std::string> lines = split(csv_text, '\n');
  // The first line names the columns.
  for (std::size_t index = 1; index < lines.size(); ++index) {
    const std::vector<std::string> fields = split(lines[index], ',');
    if (fields.size() != kTrainingLogColumns) {
      continue;
    }
    const auto step = parse_number(fields[1]);
    const auto train = parse_number(fields[4]);
    const auto english = parse_number(fields[5]);
    const auto conversation = parse_number(fields[6]);
    const auto speed = parse_number(fields[7]);
    const auto hours = parse_number(fields[8]);
    if (!step || !train || !english || !conversation || !speed || !hours) {
      continue;
    }
    EvaluationRow row;
    row.time = fields[0];
    row.step = static_cast<std::int64_t>(*step);
    row.stage = fields[3];
    row.train_bits = *train;
    row.english_bits = *english;
    row.conversation_bits = *conversation;
    row.bytes_per_second = *speed;
    row.training_hours = *hours;
    rows.push_back(row);
  }
  return rows;
}

std::vector<EvaluationRow> current_history(const std::vector<EvaluationRow>& rows) {
  std::vector<EvaluationRow> kept;
  for (const EvaluationRow& row : rows) {
    while (!kept.empty() && kept.back().step >= row.step) {
      kept.pop_back();
    }
    kept.push_back(row);
  }
  return kept;
}

std::optional<MemoryStatus> parse_memory_info(const std::string& meminfo_text) {
  std::optional<double> total;
  std::optional<double> available;
  std::optional<double> swap_total;
  std::optional<double> swap_free;
  for (const std::string& line : split(meminfo_text, '\n')) {
    const std::vector<std::string> words = split(line, ' ');
    std::vector<std::string> filled;
    for (const std::string& word : words) {
      if (!word.empty()) {
        filled.push_back(word);
      }
    }
    if (filled.size() < 2) {
      continue;
    }
    const auto kilobytes = parse_number(filled[1]);
    if (!kilobytes) {
      continue;
    }
    if (filled[0] == "MemTotal:") {
      total = *kilobytes;
    } else if (filled[0] == "MemAvailable:") {
      available = *kilobytes;
    } else if (filled[0] == "SwapTotal:") {
      swap_total = *kilobytes;
    } else if (filled[0] == "SwapFree:") {
      swap_free = *kilobytes;
    }
  }
  if (!total || !available || !swap_total || !swap_free) {
    return std::nullopt;
  }
  MemoryStatus status;
  status.total_gigabytes = *total / kKilobytesPerGigabyte;
  status.available_gigabytes = *available / kKilobytesPerGigabyte;
  status.swap_used_gigabytes = (*swap_total - *swap_free) / kKilobytesPerGigabyte;
  return status;
}

std::optional<GraphicsStatus> parse_graphics_query(const std::string& output) {
  const std::vector<std::string> fields = split(trim(output), ',');
  if (fields.size() != 3) {
    return std::nullopt;
  }
  const auto utilization = parse_number(fields[0]);
  const auto used = parse_number(fields[1]);
  const auto total = parse_number(fields[2]);
  if (!utilization || !used || !total) {
    return std::nullopt;
  }
  GraphicsStatus status;
  status.utilization_percent = *utilization;
  status.memory_used_gigabytes = *used / kMegabytesPerGigabyte;
  status.memory_total_gigabytes = *total / kMegabytesPerGigabyte;
  return status;
}

std::optional<WritingSample> parse_latest_sample(const std::string& samples_text) {
  const std::size_t heading_start = samples_text.rfind(kSampleHeadingMark);
  if (heading_start == std::string::npos) {
    return std::nullopt;
  }
  const std::size_t heading_end = samples_text.find('\n', heading_start);
  if (heading_end == std::string::npos) {
    return std::nullopt;
  }
  const std::size_t mark_length = std::string(kSampleHeadingMark).size();
  WritingSample sample;
  sample.heading = trim(samples_text.substr(heading_start + mark_length, heading_end - heading_start - mark_length));
  sample.text = trim(samples_text.substr(heading_end + 1));
  return sample;
}

TeacherBatchProgress parse_teacher_batch_log(const std::string& log_text) {
  TeacherBatchProgress progress;
  for (const std::string& raw_line : split(log_text, '\n')) {
    const std::string line = trim(raw_line);
    if (line.empty()) {
      continue;
    }
    if (starts_with(line, "chat ") && line.find(kKeptMark) != std::string::npos) {
      ++progress.kept;
    } else if (starts_with(line, "chat ") && line.find(kDroppedMark) != std::string::npos) {
      ++progress.dropped;
    } else if (starts_with(line, kFinishedMark)) {
      progress.finished = true;
    }
    progress.last_line = line;
  }
  return progress;
}

std::vector<std::string> last_lines(const std::string& text, std::size_t count) {
  std::vector<std::string> filled;
  for (const std::string& line : split(text, '\n')) {
    if (!trim(line).empty()) {
      filled.push_back(line);
    }
  }
  if (filled.size() <= count) {
    return filled;
  }
  return std::vector<std::string>(filled.end() - static_cast<std::ptrdiff_t>(count), filled.end());
}

}  // namespace localmind
