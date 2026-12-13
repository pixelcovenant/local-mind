#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include <torch/torch.h>

#include "mind/pmm_model.h"
#include "mind/sparse_adagrad.h"

namespace localmind {

// Where training is in its curriculum (outline PART 4, TRAINING).
struct TrainerState {
  std::int64_t step = 0;
  std::int64_t bytes_seen = 0;
  std::string stage = "english";
  double training_seconds_in_stage = 0.0;
  double total_training_seconds = 0.0;
  double best_validation_bits = 1e9;
  std::int64_t evaluations_without_improvement = 0;
};

// Saves to <run_folder>/checkpoint, keeping the one before it as
// <run_folder>/checkpoint.previous. The new checkpoint is written in full to a
// temporary folder first, so a crash mid-save never damages the last good one.
void save_checkpoint(const std::string& run_folder, PmmModel& model, torch::optim::AdamW& dense_optimizer,
                     SparseRowAdagrad& memory_optimizer, const TrainerState& state);

// Loads the newest readable checkpoint into model and optimizers and returns
// its trainer state, or nothing if no checkpoint exists. Falls back to the
// previous checkpoint if the newest is damaged; throws if both are.
std::optional<TrainerState> load_checkpoint(const std::string& run_folder, PmmModel& model,
                                            torch::optim::AdamW* dense_optimizer, SparseRowAdagrad* memory_optimizer,
                                            std::string& loaded_from);

}  // namespace localmind
