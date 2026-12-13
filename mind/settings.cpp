#include "mind/settings.h"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace localmind {

namespace {

// "none" is the empty list, so a setting can never be silently left blank.
std::vector<std::int64_t> parse_integer_list(const std::string& text) {
  std::vector<std::int64_t> values;
  if (text == "none") {
    return values;
  }
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (item.empty()) {
      continue;
    }
    values.push_back(std::stoll(item));
  }
  return values;
}

}  // namespace

OptionMap::OptionMap(int argument_count, char** arguments) {
  for (int index = 1; index < argument_count; ++index) {
    const std::string name = arguments[index];
    if (name.rfind("--", 0) != 0) {
      throw std::invalid_argument("expected an option starting with --, got " + name);
    }
    if (index + 1 >= argument_count) {
      throw std::invalid_argument("missing value for " + name);
    }
    values_[name.substr(2)] = arguments[++index];
  }
}

OptionMap::OptionMap(std::map<std::string, std::string> values) : values_(std::move(values)) {}

bool OptionMap::has(const std::string& name) const { return values_.contains(name); }

std::string OptionMap::text(const std::string& name) const {
  const auto found = values_.find(name);
  if (found == values_.end()) {
    throw std::invalid_argument("missing required setting --" + name);
  }
  return found->second;
}

std::int64_t OptionMap::integer(const std::string& name) const {
  const std::string value = text(name);
  std::size_t used = 0;
  const long long parsed = std::stoll(value, &used);
  if (used != value.size()) {
    throw std::invalid_argument("setting --" + name + " is not a whole number: " + value);
  }
  return parsed;
}

double OptionMap::number(const std::string& name) const {
  const std::string value = text(name);
  std::size_t used = 0;
  const double parsed = std::stod(value, &used);
  if (used != value.size()) {
    throw std::invalid_argument("setting --" + name + " is not a number: " + value);
  }
  return parsed;
}

ModelSettings read_model_settings(const OptionMap& options) {
  ModelSettings settings;
  settings.context_bytes = options.integer("context_bytes");
  settings.model_width = options.integer("model_width");
  settings.layer_count = options.integer("layer_count");
  settings.attention_heads = options.integer("attention_heads");
  settings.memory_layers = parse_integer_list(options.text("memory_layers"));
  settings.memory_keys_per_half = options.integer("memory_keys_per_half");
  settings.memory_key_width = options.integer("memory_key_width");
  settings.memory_heads = options.integer("memory_heads");
  settings.memory_top_k = options.integer("memory_top_k");
  settings.workbench_width = options.integer("workbench_width");
  settings.ternary_weights = options.integer("ternary_weights") != 0;
  settings.context_memory_rows = options.integer("context_memory_rows");
  settings.loop_first_block = options.integer("loop_first_block");
  settings.loop_last_block = options.integer("loop_last_block");
  settings.loop_passes = options.integer("loop_passes");
  validate_model_settings(settings);
  return settings;
}

TrainingSettings read_training_settings(const OptionMap& options) {
  TrainingSettings settings;
  settings.seed = static_cast<std::uint64_t>(options.integer("seed"));
  settings.batch_size = options.integer("batch_size");
  settings.micro_batches = options.integer("micro_batches");
  if (settings.micro_batches < 1 || settings.batch_size % settings.micro_batches != 0) {
    throw std::invalid_argument("micro_batches must be at least 1 and divide batch_size evenly");
  }
  settings.learning_rate = options.number("learning_rate");
  settings.memory_learning_rate = options.number("memory_learning_rate");
  settings.warmup_steps = options.integer("warmup_steps");
  settings.weight_decay = options.number("weight_decay");
  settings.gradient_clip = options.number("gradient_clip");
  settings.evaluate_every_steps = options.integer("evaluate_every_steps");
  settings.evaluation_batches = options.integer("evaluation_batches");
  settings.sample_bytes = options.integer("sample_bytes");
  settings.sample_temperature = options.number("sample_temperature");
  settings.checkpoint_every_minutes = options.number("checkpoint_every_minutes");
  settings.english_stage_max_hours = options.number("english_stage_max_hours");
  settings.plateau_patience_evaluations = options.integer("plateau_patience_evaluations");
  settings.plateau_min_improvement_bits = options.number("plateau_min_improvement_bits");
  settings.spike_tolerance_bits = options.number("spike_tolerance_bits");
  settings.conversation_share = options.number("conversation_share");
  settings.half_precision = options.integer("half_precision") != 0;
  settings.loss_scale_start = options.number("loss_scale_start");
  settings.loss_scale_growth_steps = options.integer("loss_scale_growth_steps");
  settings.hand_set_start = options.integer("hand_set_start") != 0;
  settings.counting_bytes = options.integer("counting_bytes");
  settings.counting_smoothing = options.number("counting_smoothing");
  return settings;
}

RunPaths read_run_paths(const OptionMap& options) {
  RunPaths paths;
  paths.data_folder = options.text("data_folder");
  paths.run_folder = options.text("run_folder");
  return paths;
}

void validate_model_settings(const ModelSettings& settings) {
  if (settings.context_bytes <= 0 || settings.model_width <= 0 || settings.layer_count <= 0) {
    throw std::invalid_argument("context_bytes, model_width and layer_count must be positive");
  }
  if (settings.attention_heads <= 0 || settings.model_width % settings.attention_heads != 0) {
    throw std::invalid_argument("model_width must divide evenly into attention_heads");
  }
  if ((settings.model_width / settings.attention_heads) % 2 != 0) {
    throw std::invalid_argument("attention head width must be even for rotary positions");
  }
  for (const std::int64_t layer : settings.memory_layers) {
    if (layer < 0 || layer >= settings.layer_count) {
      throw std::invalid_argument("memory_layers lists a layer that does not exist");
    }
  }
  if (settings.memory_top_k <= 0 || settings.memory_top_k > settings.memory_keys_per_half) {
    throw std::invalid_argument("memory_top_k must be between 1 and memory_keys_per_half");
  }
  if (settings.memory_heads <= 0 || settings.memory_key_width <= 0 || settings.workbench_width <= 0) {
    throw std::invalid_argument("memory_heads, memory_key_width and workbench_width must be positive");
  }
  if (settings.context_memory_rows < 0) {
    throw std::invalid_argument("context_memory_rows must be 0 (none) or positive");
  }
  if (settings.loop_passes < 1) {
    throw std::invalid_argument("loop_passes must be at least 1 (1 means no loop)");
  }
  // Block 0 is where the context memory joins, so it always runs once.
  if (settings.loop_first_block < 1 || settings.loop_first_block > settings.loop_last_block ||
      settings.loop_last_block >= settings.layer_count) {
    throw std::invalid_argument("the looped blocks must be a range of existing blocks after block 0");
  }
}

}  // namespace localmind
