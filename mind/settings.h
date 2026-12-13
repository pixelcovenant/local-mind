#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace localmind {

// The shape of the Paged Memory Model. Values come from content/pmm.json.
struct ModelSettings {
  std::int64_t context_bytes = 0;
  std::int64_t model_width = 0;
  std::int64_t layer_count = 0;
  std::int64_t attention_heads = 0;
  std::vector<std::int64_t> memory_layers;
  std::int64_t memory_keys_per_half = 0;
  std::int64_t memory_key_width = 0;
  std::int64_t memory_heads = 0;
  std::int64_t memory_top_k = 0;
  std::int64_t workbench_width = 0;
  bool ternary_weights = false;
  // Rows of the context memory's hashed three-byte table; 0 means no context
  // memory (as in a normal network).
  std::int64_t context_memory_rows = 0;
  // The looped core: blocks loop_first_block .. loop_last_block run up to
  // loop_passes times per byte with the same weights, so the model can think
  // longer without more parameters. loop_passes 1 means no loop.
  std::int64_t loop_first_block = 0;
  std::int64_t loop_last_block = 0;
  std::int64_t loop_passes = 0;

  std::int64_t memory_slot_count() const { return memory_keys_per_half * memory_keys_per_half; }
};

struct TrainingSettings {
  std::uint64_t seed = 0;
  std::int64_t batch_size = 0;
  // Each batch is split into this many pieces whose gradients are added up:
  // the same training with less graphics memory (a looped core needs more).
  std::int64_t micro_batches = 0;
  double learning_rate = 0.0;
  double memory_learning_rate = 0.0;
  std::int64_t warmup_steps = 0;
  double weight_decay = 0.0;
  double gradient_clip = 0.0;
  std::int64_t evaluate_every_steps = 0;
  std::int64_t evaluation_batches = 0;
  std::int64_t sample_bytes = 0;
  double sample_temperature = 0.0;
  double checkpoint_every_minutes = 0.0;
  double english_stage_max_hours = 0.0;
  std::int64_t plateau_patience_evaluations = 0;
  double plateau_min_improvement_bits = 0.0;
  // A held-back score this much worse than the best so far means training
  // blew up: it rolls back to the last checkpoint instead of saving.
  double spike_tolerance_bits = 0.0;
  double conversation_share = 0.0;
  // 16-bit training on the graphics card with dynamic loss scaling.
  bool half_precision = false;
  double loss_scale_start = 0.0;
  std::int64_t loss_scale_growth_steps = 0;
  // The hand-set start (outline PART 2): counted context pages.
  bool hand_set_start = false;
  std::int64_t counting_bytes = 0;
  double counting_smoothing = 0.0;
};

struct RunPaths {
  std::string data_folder;
  std::string run_folder;
};

// Command-line options as "--name value" pairs.
class OptionMap {
 public:
  OptionMap(int argument_count, char** arguments);
  explicit OptionMap(std::map<std::string, std::string> values);

  std::string text(const std::string& name) const;
  std::int64_t integer(const std::string& name) const;
  double number(const std::string& name) const;
  bool has(const std::string& name) const;

 private:
  std::map<std::string, std::string> values_;
};

// Every setting is required: a missing one is an error, never a hidden default.
ModelSettings read_model_settings(const OptionMap& options);
TrainingSettings read_training_settings(const OptionMap& options);
RunPaths read_run_paths(const OptionMap& options);

// Checks that the settings describe a model that can be built.
void validate_model_settings(const ModelSettings& settings);

}  // namespace localmind
