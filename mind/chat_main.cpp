// pmm_chat: talk with the newest checkpoint in the terminal.
// Runs on the CPU, one byte per step (mind/chat_engine.h), and reads every
// page row from the SSD (mind/page_store.h): the page memory is not kept in
// RAM. Reports its writing speed after each reply.

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>

#include <torch/torch.h>

#include "mind/byte_data.h"
#include "mind/chat_engine.h"
#include "mind/checkpoint.h"
#include "mind/device.h"
#include "mind/generation.h"
#include "mind/page_store.h"
#include "mind/settings.h"

namespace {

// Average English word length plus the space after it, used to turn the
// measured bytes per second into the words-per-second target.
constexpr double kBytesPerEnglishWord = 6.0;
constexpr const char* kPageFolderName = "chat_pages";

struct ReplyMeasure {
  double seconds = 0.0;
  std::int64_t bytes = 0;
  std::int64_t rows_read = 0;
  std::int64_t rows_from_ssd = 0;
  double seconds_reading_pages = 0.0;
  std::int64_t loop_passes = 0;
};

void print_reply(const std::string& reply, const ReplyMeasure& measure) {
  std::string shown = reply;
  if (!shown.empty() && static_cast<std::uint8_t>(shown.back()) == localmind::kTurnEnd) {
    shown.pop_back();
  }
  const double bytes_per_second = static_cast<double>(measure.bytes) / measure.seconds;
  std::printf("PMM: %s\n", localmind::make_printable(shown).c_str());
  std::printf("     (%lld bytes in %.2f s: %.0f bytes/s, about %.0f words/s; %lld page rows, %lld of them from the SSD "
              "and the rest from the RAM cache; %.0f%% of the time spent reading pages; %.2f looped-core passes per byte)\n\n",
              static_cast<long long>(measure.bytes), measure.seconds, bytes_per_second, bytes_per_second / kBytesPerEnglishWord,
              static_cast<long long>(measure.rows_read), static_cast<long long>(measure.rows_from_ssd),
              100.0 * measure.seconds_reading_pages / measure.seconds,
              static_cast<double>(measure.loop_passes) / static_cast<double>(measure.bytes));
}

}  // namespace

int main(int argument_count, char** arguments) {
  try {
    const localmind::OptionMap options(argument_count, arguments);
    const localmind::ModelSettings model_settings = localmind::read_model_settings(options);
    const std::string run_folder = options.text("run_folder");
    localmind::prepare_device("cpu");

    localmind::PmmModel model(model_settings);
    std::string loaded_from;
    const auto state = localmind::load_checkpoint(run_folder, model, nullptr, nullptr, loaded_from);
    if (!state.has_value()) {
      std::fprintf(stderr, "No checkpoint in %s yet. Training saves the first one after an hour.\n", run_folder.c_str());
      return 1;
    }
    const std::string page_folder = (std::filesystem::path(run_folder) / kPageFolderName).string();
    if (!localmind::page_tables_match(page_folder, state->step)) {
      std::printf("Writing this checkpoint's pages to %s (once per checkpoint)...\n", page_folder.c_str());
      localmind::export_page_tables(model->memory_values(), page_folder, state->step);
    }
    model->drop_page_memory_from_ram();
    localmind::PageStore pages(page_folder, model->page_table_shapes(), options.integer("page_cache_megabytes"));
    localmind::ChatEngine engine(model, pages, static_cast<int>(options.integer("threads")),
                                 options.number("loop_exit_change"));

    std::printf("Loaded %s: step %lld, %.1f hours of training, stage %s.\n", loaded_from.c_str(),
                static_cast<long long>(state->step), state->total_training_seconds / 3600.0, state->stage.c_str());
    std::printf("Type a message and press Enter. An empty line quits.\n\n");

    localmind::GenerationSettings settings;
    settings.max_bytes = options.integer("reply_max_bytes");
    settings.temperature = options.number("temperature");
    settings.stop_byte = localmind::kTurnEnd;
    std::mt19937_64 generator(std::random_device{}());

    while (true) {
      std::printf("You: ");
      std::fflush(stdout);
      std::string line;
      if (!std::getline(std::cin, line) || line.empty()) {
        return 0;
      }
      const std::string input = static_cast<char>(localmind::kUserTurn) + line + static_cast<char>(localmind::kTurnEnd) +
                                static_cast<char>(localmind::kAssistantTurn);
      const std::int64_t rows_before = pages.rows_read();
      const std::int64_t passes_before = engine.loop_passes_run();
      const std::int64_t ssd_rows_before = pages.rows_from_ssd();
      const double reading_before = pages.seconds_reading();
      const auto start = std::chrono::steady_clock::now();
      const std::string reply = localmind::continue_chat(engine, input, settings, generator);

      ReplyMeasure measure;
      measure.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      // The input bytes are fed through the same steps, so they count too.
      measure.bytes = static_cast<std::int64_t>(input.size() + reply.size());
      measure.rows_read = pages.rows_read() - rows_before;
      measure.rows_from_ssd = pages.rows_from_ssd() - ssd_rows_before;
      measure.seconds_reading_pages = pages.seconds_reading() - reading_before;
      measure.loop_passes = engine.loop_passes_run() - passes_before;
      if (reply.empty() || static_cast<std::uint8_t>(reply.back()) != localmind::kTurnEnd) {
        // The reply was cut at reply_max_bytes: close the turn so the next one starts cleanly.
        localmind::GenerationSettings close_turn = settings;
        close_turn.max_bytes = 0;
        localmind::continue_chat(engine, std::string(1, static_cast<char>(localmind::kTurnEnd)), close_turn, generator);
      }
      print_reply(reply, measure);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "pmm_chat: %s\n", error.what());
    return 1;
  }
}
