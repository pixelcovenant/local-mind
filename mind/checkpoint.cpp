#include "mind/checkpoint.h"

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace localmind {

namespace {

namespace fs = std::filesystem;

constexpr const char* kCurrentName = "checkpoint";
constexpr const char* kPreviousName = "checkpoint.previous";
constexpr const char* kPartialName = "checkpoint.partial";
constexpr const char* kStateFile = "state.txt";
constexpr const char* kModelFile = "model.pt";
constexpr const char* kDenseOptimizerFile = "dense_optimizer.pt";
constexpr const char* kMemoryOptimizerFile = "memory_optimizer.pt";
// Written last: a checkpoint folder without it was never finished.
constexpr const char* kCompleteMarker = "complete";

void write_state(const fs::path& path, const TrainerState& state) {
  std::ofstream file(path);
  file.precision(17);
  file << "step=" << state.step << "\n";
  file << "bytes_seen=" << state.bytes_seen << "\n";
  file << "stage=" << state.stage << "\n";
  file << "training_seconds_in_stage=" << state.training_seconds_in_stage << "\n";
  file << "total_training_seconds=" << state.total_training_seconds << "\n";
  file << "best_validation_bits=" << state.best_validation_bits << "\n";
  file << "evaluations_without_improvement=" << state.evaluations_without_improvement << "\n";
  if (!file) {
    throw std::runtime_error("could not write " + path.string());
  }
}

TrainerState read_state(const fs::path& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("could not read " + path.string());
  }
  std::map<std::string, std::string> values;
  std::string line;
  while (std::getline(file, line)) {
    const std::size_t equals = line.find('=');
    if (equals != std::string::npos) {
      values[line.substr(0, equals)] = line.substr(equals + 1);
    }
  }
  TrainerState state;
  state.step = std::stoll(values.at("step"));
  state.bytes_seen = std::stoll(values.at("bytes_seen"));
  state.stage = values.at("stage");
  state.training_seconds_in_stage = std::stod(values.at("training_seconds_in_stage"));
  state.total_training_seconds = std::stod(values.at("total_training_seconds"));
  state.best_validation_bits = std::stod(values.at("best_validation_bits"));
  state.evaluations_without_improvement = std::stoll(values.at("evaluations_without_improvement"));
  return state;
}

TrainerState load_from_folder(const fs::path& folder, PmmModel& model, torch::optim::AdamW* dense_optimizer,
                              SparseRowAdagrad* memory_optimizer) {
  if (!fs::exists(folder / kCompleteMarker)) {
    throw std::runtime_error(folder.string() + " is not a finished checkpoint");
  }
  // Load onto the device the model already lives on: a checkpoint saved by
  // training on the graphics card must also load into chat on the CPU.
  const torch::Device device = model->parameters().front().device();
  torch::load(model, (folder / kModelFile).string(), device);
  if (dense_optimizer != nullptr) {
    torch::load(*dense_optimizer, (folder / kDenseOptimizerFile).string());
  }
  if (memory_optimizer != nullptr) {
    std::vector<torch::Tensor> sums;
    torch::load(sums, (folder / kMemoryOptimizerFile).string(), device);
    auto& target = memory_optimizer->squared_gradient_sums();
    if (sums.size() != target.size()) {
      throw std::runtime_error("memory optimizer state does not match the model");
    }
    for (std::size_t index = 0; index < sums.size(); ++index) {
      target[index].copy_(sums[index]);
    }
  }
  return read_state(folder / kStateFile);
}

}  // namespace

void save_checkpoint(const std::string& run_folder, PmmModel& model, torch::optim::AdamW& dense_optimizer,
                     SparseRowAdagrad& memory_optimizer, const TrainerState& state) {
  const fs::path root(run_folder);
  const fs::path partial = root / kPartialName;
  fs::remove_all(partial);
  fs::create_directories(partial);

  torch::save(model, (partial / kModelFile).string());
  torch::save(dense_optimizer, (partial / kDenseOptimizerFile).string());
  torch::save(memory_optimizer.squared_gradient_sums(), (partial / kMemoryOptimizerFile).string());
  write_state(partial / kStateFile, state);
  std::ofstream(partial / kCompleteMarker) << "ok\n";

  const fs::path current = root / kCurrentName;
  const fs::path previous = root / kPreviousName;
  if (fs::exists(current)) {
    fs::remove_all(previous);
    fs::rename(current, previous);
  }
  fs::rename(partial, current);
}

std::optional<TrainerState> load_checkpoint(const std::string& run_folder, PmmModel& model,
                                            torch::optim::AdamW* dense_optimizer, SparseRowAdagrad* memory_optimizer,
                                            std::string& loaded_from) {
  const fs::path root(run_folder);
  const fs::path current = root / kCurrentName;
  const fs::path previous = root / kPreviousName;
  if (!fs::exists(current) && !fs::exists(previous)) {
    return std::nullopt;
  }

  std::string current_error;
  if (fs::exists(current)) {
    try {
      TrainerState state = load_from_folder(current, model, dense_optimizer, memory_optimizer);
      loaded_from = current.string();
      return state;
    } catch (const std::exception& error) {
      current_error = error.what();
    }
  }
  if (!fs::exists(previous)) {
    throw std::runtime_error("the only checkpoint is damaged: " + current_error);
  }
  TrainerState state = load_from_folder(previous, model, dense_optimizer, memory_optimizer);
  loaded_from = previous.string() + " (newest was damaged: " + current_error + ")";
  return state;
}

}  // namespace localmind
