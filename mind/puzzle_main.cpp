// pmm_puzzles: how often a trained model answers the held-back reasoning
// puzzles (tools/make_puzzles.py) exactly right, for every number of looped
// passes from 1 to loop_passes, split by how many steps deep the answer is.
//
// A puzzle counts as right when, reading the prompt and then the true answer,
// the model's most likely next byte is correct at every answer byte and at
// the newline that ends it: the same as writing the answer greedily.

#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mind/checkpoint.h"
#include "mind/device.h"
#include "mind/pmm_model.h"
#include "mind/settings.h"

namespace {

constexpr std::int64_t kPuzzlesPerBatch = 100;
constexpr char kPadding = '\n';

struct Puzzle {
  std::string prompt;
  std::string answer;
  std::int64_t depth = 0;
};

std::vector<Puzzle> read_puzzles(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open " + path + " (run tools/make_puzzles.py first)");
  }
  std::vector<Puzzle> puzzles;
  std::string line;
  while (std::getline(file, line)) {
    std::stringstream fields(line);
    Puzzle puzzle;
    std::string depth;
    if (!std::getline(fields, puzzle.prompt, '\t') || !std::getline(fields, puzzle.answer, '\t') ||
        !std::getline(fields, depth, '\t')) {
      throw std::runtime_error("badly formed puzzle line in " + path + ": " + line);
    }
    puzzle.depth = std::stoll(depth);
    puzzles.push_back(puzzle);
  }
  return puzzles;
}

// Whether each puzzle in [first, last) is answered exactly right.
std::vector<bool> answer_batch(localmind::PmmModel& model, const std::vector<Puzzle>& puzzles, std::size_t first,
                               std::size_t last, std::int64_t passes, const torch::Device& device) {
  std::size_t longest = 0;
  for (std::size_t index = first; index < last; ++index) {
    longest = std::max(longest, puzzles[index].prompt.size() + puzzles[index].answer.size() + 1);
  }
  const auto rows = static_cast<std::int64_t>(last - first);
  torch::Tensor bytes = torch::full({rows, static_cast<std::int64_t>(longest)}, static_cast<std::int64_t>(kPadding), torch::kInt64);
  for (std::size_t index = first; index < last; ++index) {
    const std::string text = puzzles[index].prompt + puzzles[index].answer + kPadding;
    for (std::size_t position = 0; position < text.size(); ++position) {
      bytes[static_cast<std::int64_t>(index - first)][static_cast<std::int64_t>(position)] =
          static_cast<std::int64_t>(static_cast<std::uint8_t>(text[position]));
    }
  }
  const torch::Tensor predicted = model->forward(bytes.to(device), passes).argmax(-1).to(torch::kCPU);

  std::vector<bool> right;
  for (std::size_t index = first; index < last; ++index) {
    const auto row = static_cast<std::int64_t>(index - first);
    const std::int64_t answer_start = static_cast<std::int64_t>(puzzles[index].prompt.size());
    const std::int64_t answer_end = answer_start + static_cast<std::int64_t>(puzzles[index].answer.size());
    bool all_correct = true;
    // The byte at position p is predicted from position p - 1.
    for (std::int64_t position = answer_start; position <= answer_end; ++position) {
      if (predicted[row][position - 1].item<std::int64_t>() != bytes[row][position].item<std::int64_t>()) {
        all_correct = false;
        break;
      }
    }
    right.push_back(all_correct);
  }
  return right;
}

}  // namespace

int main(int argument_count, char** arguments) {
  try {
    const localmind::OptionMap options(argument_count, arguments);
    const localmind::ModelSettings model_settings = localmind::read_model_settings(options);
    const std::string run_folder = options.text("run_folder");
    const std::vector<Puzzle> puzzles = read_puzzles(options.text("puzzles"));
    const torch::Device device = localmind::prepare_device(options.text("device"));

    localmind::PmmModel model(model_settings);
    model->to(device);
    std::string loaded_from;
    if (!localmind::load_checkpoint(run_folder, model, nullptr, nullptr, loaded_from).has_value()) {
      throw std::runtime_error("no checkpoint in " + run_folder);
    }
    model->eval();
    torch::NoGradGuard no_gradient;
    std::printf("%s, %zu puzzles\n", loaded_from.c_str(), puzzles.size());

    for (std::int64_t passes = 1; passes <= model_settings.loop_passes; ++passes) {
      std::map<std::int64_t, std::pair<std::int64_t, std::int64_t>> right_and_total_by_depth;
      std::int64_t right_overall = 0;
      for (std::size_t first = 0; first < puzzles.size(); first += kPuzzlesPerBatch) {
        const std::size_t last = std::min(puzzles.size(), first + static_cast<std::size_t>(kPuzzlesPerBatch));
        const std::vector<bool> right = answer_batch(model, puzzles, first, last, passes, device);
        for (std::size_t index = first; index < last; ++index) {
          auto& counts = right_and_total_by_depth[puzzles[index].depth];
          counts.first += right[index - first] ? 1 : 0;
          counts.second += 1;
          right_overall += right[index - first] ? 1 : 0;
        }
      }
      std::printf("passes %lld: %.1f%% right overall; by steps deep:", static_cast<long long>(passes),
                  100.0 * static_cast<double>(right_overall) / static_cast<double>(puzzles.size()));
      for (const auto& [depth, counts] : right_and_total_by_depth) {
        std::printf("  %lld: %.0f%%", static_cast<long long>(depth),
                    100.0 * static_cast<double>(counts.first) / static_cast<double>(counts.second));
      }
      std::printf("\n");
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "pmm_puzzles: %s\n", error.what());
    return 1;
  }
}
