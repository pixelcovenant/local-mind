#include <cstdint>
#include <string>
#include <vector>

#include "monitor/run_status.h"
#include "tests/check.h"

LM_TEST(training_log_rows_parse_and_half_written_rows_are_skipped) {
  const std::string csv =
      "time,step,bytes_seen,stage,train_bits_per_byte,english_validation_bits_per_byte,"
      "conversation_validation_bits_per_byte,bytes_per_second,training_hours\n"
      "2026-12-12 23:05:01,254000,1040384000,english,1.55072,1.56226,2.107,29684,9.5\n"
      "2026-12-12 23:09:35,256000,1048576000,english,2.58807,1.65457,2.24256,30782.2,9.6\n"
      "2026-12-12 23:14:00,258000,10565";
  const auto rows = localmind::parse_training_log(csv);
  LM_CHECK(rows.size() == 2);
  LM_CHECK(rows[0].step == 254000);
  LM_CHECK(rows[0].stage == "english");
  LM_CHECK(rows[1].train_bits > 2.58 && rows[1].train_bits < 2.59);
  LM_CHECK(rows[1].english_bits > 1.654 && rows[1].english_bits < 1.655);
  LM_CHECK(rows[1].training_hours > 9.59 && rows[1].training_hours < 9.61);
}

LM_TEST(current_history_drops_rows_abandoned_by_a_rollback) {
  std::vector<localmind::EvaluationRow> rows(5);
  const std::int64_t steps[] = {2000, 4000, 6000, 4000, 6000};
  const double english[] = {1.9, 1.8, 2.5, 1.79, 1.78};
  for (std::size_t index = 0; index < rows.size(); ++index) {
    rows[index].step = steps[index];
    rows[index].english_bits = english[index];
  }
  const auto history = localmind::current_history(rows);
  LM_CHECK(history.size() == 3);
  LM_CHECK(history[1].step == 4000 && history[1].english_bits == 1.79);
  LM_CHECK(history[2].step == 6000 && history[2].english_bits == 1.78);
}

LM_TEST(memory_info_gives_gigabytes_and_needs_every_field) {
  const std::string meminfo =
      "MemTotal:       32768000 kB\nMemFree:         1000000 kB\nMemAvailable:   16384000 kB\n"
      "SwapTotal:      32768000 kB\nSwapFree:       24576000 kB\n";
  const auto status = localmind::parse_memory_info(meminfo);
  LM_CHECK(status.has_value());
  LM_CHECK(status->total_gigabytes > 31.24 && status->total_gigabytes < 31.26);
  LM_CHECK(status->available_gigabytes > 15.62 && status->available_gigabytes < 15.63);
  LM_CHECK(status->swap_used_gigabytes > 7.81 && status->swap_used_gigabytes < 7.82);
  LM_CHECK(!localmind::parse_memory_info("MemTotal: 1 kB\n").has_value());
}

LM_TEST(graphics_query_parses_and_rejects_errors) {
  const auto status = localmind::parse_graphics_query("98, 5120, 6144\n");
  LM_CHECK(status.has_value());
  LM_CHECK(status->utilization_percent == 98.0);
  LM_CHECK(status->memory_used_gigabytes == 5.0);
  LM_CHECK(status->memory_total_gigabytes == 6.0);
  LM_CHECK(!localmind::parse_graphics_query("NVIDIA-SMI has failed").has_value());
}

LM_TEST(latest_writing_sample_is_the_last_one) {
  const std::string samples =
      "=== step 2000, 2026-12-12 04:07:54, stage english\nEnglish: old text\n\n"
      "=== step 4000, 2026-12-12 04:12:00, stage english\nEnglish: new text\nChat: [USER] hi [END]\n";
  const auto sample = localmind::parse_latest_sample(samples);
  LM_CHECK(sample.has_value());
  LM_CHECK(sample->heading == "step 4000, 2026-12-12 04:12:00, stage english");
  LM_CHECK(sample->text == "English: new text\nChat: [USER] hi [END]");
  LM_CHECK(!localmind::parse_latest_sample("nothing yet").has_value());
}

LM_TEST(teacher_batch_log_counts_kept_and_dropped_chats) {
  const std::string log =
      "chat 1: dropped (broken JSON)\nchat 2: kept (8 messages, relaxed)\nchat 3: kept (6 messages, switching)\n";
  const auto progress = localmind::parse_teacher_batch_log(log);
  LM_CHECK(progress.kept == 2);
  LM_CHECK(progress.dropped == 1);
  LM_CHECK(!progress.finished);
  LM_CHECK(progress.last_line == "chat 3: kept (6 messages, switching)");
  const auto finished = localmind::parse_teacher_batch_log(log + "\nKept 2 of 3 chats in 4.0 minutes. Dropped: x\n");
  LM_CHECK(finished.finished);
}

LM_TEST(last_lines_skips_blank_lines) {
  const auto lines = localmind::last_lines("a\n\nb\nc\n\n", 2);
  LM_CHECK(lines.size() == 2);
  LM_CHECK(lines[0] == "b");
  LM_CHECK(lines[1] == "c");
}
