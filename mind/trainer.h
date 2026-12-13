#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <random>
#include <string>

#include <torch/torch.h>

#include "mind/byte_data.h"
#include "mind/checkpoint.h"
#include "mind/loss_scaler.h"
#include "mind/pmm_model.h"
#include "mind/settings.h"
#include "mind/sparse_adagrad.h"

namespace localmind {

// Curriculum stage names (outline PART 4, TRAINING). The coding stage needs
// coding datasets the owner has not approved yet.
inline constexpr const char* kEnglishStage = "english";
inline constexpr const char* kConversationStage = "conversation";

struct EvaluationResult {
  double english_bits_per_byte = 0.0;
  double conversation_bits_per_byte = 0.0;
  // With a looped core: English with the looped blocks run only once, to
  // show what the extra passes add. Not measured without a loop.
  double english_one_pass_bits_per_byte = 0.0;
};

class Trainer {
 public:
  Trainer(ModelSettings model_settings, TrainingSettings training_settings, RunPaths paths, torch::Device device);

  // Trains until stop_requested becomes true, then saves a checkpoint.
  void run(const std::atomic<bool>& stop_requested);

  // One optimizer step on one batch; returns the training loss in bits per byte.
  double train_step();
  EvaluationResult evaluate();
  const TrainerState& state() const { return state_; }

 private:
  void apply_learning_rate();
  double stage_metric(const EvaluationResult& result) const;
  void update_curriculum(const EvaluationResult& result);
  bool is_spike(const EvaluationResult& result) const;
  void roll_back_to_checkpoint(const EvaluationResult& result);
  void write_samples();
  void append_log_row(double train_bits, const EvaluationResult& result, double bytes_per_second);
  void log_message(const std::string& message);
  double evaluate_file(const ByteFile& file, std::int64_t passes);
  std::int64_t draw_training_passes();

  ModelSettings model_settings_;
  TrainingSettings training_settings_;
  RunPaths paths_;
  torch::Device device_;
  PmmModel model_{nullptr};
  std::unique_ptr<torch::optim::AdamW> dense_optimizer_;
  std::unique_ptr<SparseRowAdagrad> memory_optimizer_;
  // Only in 16-bit training. Starts again at loss_scale_start after a
  // restart; it settles within a few hundred steps.
  std::unique_ptr<LossScaler> loss_scaler_;
  std::unique_ptr<ByteFile> english_train_;
  std::unique_ptr<ByteFile> english_validation_;
  std::unique_ptr<ByteFile> conversation_train_;
  std::unique_ptr<ByteFile> conversation_validation_;
  std::mt19937_64 batch_generator_;
  // Draws how many times the looped core runs in each training step.
  std::mt19937_64 pass_generator_;
  TrainerState state_;
  // Roll-backs since this process started; each one moves the batch
  // sequence, so the data that set off a blow-up is not fed again.
  std::int64_t rollbacks_ = 0;
  bool waiting_for_coding_data_logged_ = false;
};

}  // namespace localmind
