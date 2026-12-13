#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace localmind {

// Readers for the files and command outputs the progress window shows.
// Plain C++ with no Qt, so the unit tests can check every one of them.

// One row of a run's log.csv (written by the trainer at each evaluation).
struct EvaluationRow {
  std::string time;
  std::int64_t step = 0;
  std::string stage;
  double train_bits = 0.0;
  double english_bits = 0.0;
  double conversation_bits = 0.0;
  double bytes_per_second = 0.0;
  double training_hours = 0.0;
};

// Rows that do not parse (a row being written right now) are skipped.
std::vector<EvaluationRow> parse_training_log(const std::string& csv_text);

// The rows of the model as it is now. After a roll-back to an earlier
// checkpoint the log has rows from the abandoned stretch; a row whose step is
// not past the one before it replaces every row from its step on.
std::vector<EvaluationRow> current_history(const std::vector<EvaluationRow>& rows);

struct MemoryStatus {
  double total_gigabytes = 0.0;
  double available_gigabytes = 0.0;
  double swap_used_gigabytes = 0.0;
};

// From the text of /proc/meminfo.
std::optional<MemoryStatus> parse_memory_info(const std::string& meminfo_text);

struct GraphicsStatus {
  double utilization_percent = 0.0;
  double memory_used_gigabytes = 0.0;
  double memory_total_gigabytes = 0.0;
};

// From `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total
// --format=csv,noheader,nounits`, for example "98, 5421, 6144".
std::optional<GraphicsStatus> parse_graphics_query(const std::string& output);

// The newest writing sample in a run's samples.txt.
struct WritingSample {
  std::string heading;  // "step 264000, 2026-12-12 22:35:42, stage conversation"
  std::string text;     // the English and chat samples as written
};

std::optional<WritingSample> parse_latest_sample(const std::string& samples_text);

// Progress of a teacher batch, from the generator's log
// (tools/generate_chats.py prints "chat N: kept ..." or "chat N: dropped ...").
struct TeacherBatchProgress {
  int kept = 0;
  int dropped = 0;
  std::string last_line;
  bool finished = false;
};

TeacherBatchProgress parse_teacher_batch_log(const std::string& log_text);

// The last `count` non-empty lines of text, oldest first.
std::vector<std::string> last_lines(const std::string& text, std::size_t count);

}  // namespace localmind
