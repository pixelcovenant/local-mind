#include "mind/chat_engine.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

namespace localmind {

namespace {

// Below this many rows a matrix is faster on one thread than shared out.
constexpr std::int64_t kRowsWorthSplitting = 256;

using ModuleMap = std::map<std::string, std::shared_ptr<torch::nn::Module>>;

std::vector<float> to_vector(const torch::Tensor& tensor) {
  const torch::Tensor values = tensor.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
  const float* first = values.data_ptr<float>();
  return std::vector<float>(first, first + values.numel());
}

torch::Tensor find_parameter(PmmModel& model, const std::string& name) {
  const torch::Tensor* found = model->named_parameters().find(name);
  if (found == nullptr) {
    throw std::runtime_error("the model has no parameter " + name);
  }
  return *found;
}

EngineMatrix linear_weights(const ModuleMap& modules, const std::string& name, bool ternary) {
  const auto found = modules.find(name);
  const auto* linear = found == modules.end() ? nullptr : dynamic_cast<TernaryLinearImpl*>(found->second.get());
  if (linear == nullptr) {
    throw std::runtime_error("the model has no linear layer " + name);
  }
  torch::NoGradGuard no_gradient;
  return EngineMatrix(linear->effective_weight(), ternary);
}

void rms_norm(const std::vector<float>& input, const std::vector<float>& scale, std::vector<float>& output) {
  double sum_of_squares = 0.0;
  for (const float value : input) {
    sum_of_squares += static_cast<double>(value) * value;
  }
  const auto inverse = static_cast<float>(1.0 / std::sqrt(sum_of_squares / static_cast<double>(input.size()) + kRmsNormEpsilon));
  for (std::size_t index = 0; index < input.size(); ++index) {
    output[index] = input[index] * inverse * scale[index];
  }
}

void add_into(std::vector<float>& target, const std::vector<float>& addition) {
  for (std::size_t index = 0; index < target.size(); ++index) {
    target[index] += addition[index];
  }
}

// Turns scores into weights that sum to 1, in place.
void softmax(std::vector<float>& scores) {
  const float largest = *std::max_element(scores.begin(), scores.end());
  float total = 0.0F;
  for (float& score : scores) {
    score = std::exp(score - largest);
    total += score;
  }
  for (float& score : scores) {
    score /= total;
  }
}

// Indices of the `count` highest scores, highest first.
std::vector<std::int64_t> best_indices(const std::vector<float>& scores, std::int64_t count) {
  std::vector<std::int64_t> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + count, order.end(),
                    [&](std::int64_t first, std::int64_t second) { return scores[static_cast<std::size_t>(first)] >
                                                                          scores[static_cast<std::size_t>(second)]; });
  order.resize(static_cast<std::size_t>(count));
  return order;
}

// How much a pass changed the thought, relative to its size.
double relative_change(const std::vector<float>& before, const std::vector<float>& after) {
  double change = 0.0;
  double size = 0.0;
  for (std::size_t index = 0; index < after.size(); ++index) {
    const double difference = static_cast<double>(after[index]) - static_cast<double>(before[index]);
    change += difference * difference;
    size += static_cast<double>(after[index]) * static_cast<double>(after[index]);
  }
  return std::sqrt(change / std::max(size, std::numeric_limits<double>::min()));
}

float gelu(float value) { return 0.5F * value * (1.0F + std::erf(value / std::sqrt(2.0F))); }

float silu(float value) { return value / (1.0F + std::exp(-value)); }

}  // namespace

EngineMatrix::EngineMatrix(const torch::Tensor& weight, bool ternary) : rows_(weight.size(0)), columns_(weight.size(1)) {
  if (ternary) {
    packed_ = std::make_shared<PackedTernaryMatrix>(weight);
  } else {
    values_ = to_vector(weight);
  }
}

void EngineMatrix::multiply(const float* input, float* output, CpuWorkers& workers) const {
  const auto multiply_rows = [&](std::int64_t first, std::int64_t last) {
    if (packed_) {
      packed_->multiply_rows(input, output, first, last);
      return;
    }
    multiply_rows_by_vector(values_.data() + first * columns_, last - first, columns_, input, output + first);
  };
  if (rows_ < kRowsWorthSplitting) {
    multiply_rows(0, rows_);
    return;
  }
  workers.split(rows_, multiply_rows);
}

ChatEngine::ChatEngine(PmmModel& model, PageStore& pages, int thread_count, double loop_exit_change)
    : settings_(model->settings()),
      pages_(pages),
      workers_(thread_count),
      loop_exit_change_(loop_exit_change),
      head_width_(settings_.model_width / settings_.attention_heads) {
  ModuleMap modules;
  for (const auto& named : model->named_modules()) {
    modules[named.key()] = named.value();
  }
  const bool ternary = settings_.ternary_weights;
  byte_embedding_ = to_vector(find_parameter(model, "byte_embedding"));

  const std::int64_t half = head_width_ / 2;
  for (std::int64_t index = 0; index < half; ++index) {
    rotary_frequencies_.push_back(std::pow(kRotaryBase, -static_cast<double>(index) / static_cast<double>(half)));
  }

  std::size_t memory_table = 0;
  const auto ring_size = static_cast<std::size_t>(settings_.attention_heads * settings_.context_bytes * head_width_);
  for (std::int64_t layer = 0; layer < settings_.layer_count; ++layer) {
    const std::string prefix = "blocks." + std::to_string(layer) + ".";
    Block block;
    block.attention_norm = to_vector(find_parameter(model, prefix + "attention_norm.scale"));
    block.mixing_norm = to_vector(find_parameter(model, prefix + "mixing_norm.scale"));
    block.query_key_value = linear_weights(modules, prefix + "attention.query_key_value", ternary);
    block.attention_output = linear_weights(modules, prefix + "attention.output", ternary);
    const bool looped = layer >= settings_.loop_first_block && layer <= settings_.loop_last_block;
    const std::int64_t cache_count = looped ? settings_.loop_passes : 1;
    for (std::int64_t pass = 0; pass < cache_count; ++pass) {
      block.caches.push_back(AttentionCache{std::vector<float>(ring_size, 0.0F), std::vector<float>(ring_size, 0.0F)});
    }
    block.uses_memory = modules.count(prefix + "memory") > 0;
    if (block.uses_memory) {
      block.memory_table = memory_table++;
      block.memory_query = linear_weights(modules, prefix + "memory.query", ternary);
      block.memory_gate = linear_weights(modules, prefix + "memory.gate", ternary);
      block.memory_output = linear_weights(modules, prefix + "memory.output", ternary);
      block.half_keys = to_vector(find_parameter(model, prefix + "memory.half_keys"));
    } else {
      block.expand = linear_weights(modules, prefix + "workbench.expand", ternary);
      block.contract = linear_weights(modules, prefix + "workbench.contract", ternary);
    }
    blocks_.push_back(std::move(block));
  }

  has_context_memory_ = settings_.context_memory_rows > 0;
  if (has_context_memory_) {
    first_context_table_ = memory_table;
    context_projection_ = linear_weights(modules, "context_memory.projection", ternary);
  }
  has_loop_input_ = model->has_loop_input();
  if (has_loop_input_) {
    loop_state_norm_ = to_vector(find_parameter(model, "loop_state_norm.scale"));
    loop_entry_norm_ = to_vector(find_parameter(model, "loop_entry_norm.scale"));
    loop_input_ = linear_weights(modules, "loop_input", ternary);
  }
  final_norm_ = to_vector(find_parameter(model, "final_norm.scale"));
  byte_head_ = linear_weights(modules, "byte_head", ternary);
  thought_.assign(static_cast<std::size_t>(settings_.model_width), 0.0F);
  scores_.assign(static_cast<std::size_t>(kByteValues), 0.0F);
}

const std::vector<float>& ChatEngine::step(std::uint8_t byte) {
  // The context pages depend only on the bytes, so their reads go out first
  // and are collected after block 0, while the SSD works in the meantime.
  PendingRead context_read;
  if (has_context_memory_) {
    const std::array<std::int64_t, 3> rows =
        context_rows(byte, previous_byte_, byte_before_previous_, settings_.context_memory_rows);
    context_read = pages_.start_read({PageAddress{first_context_table_, rows[0]}, PageAddress{first_context_table_ + 1, rows[1]},
                                      PageAddress{first_context_table_ + 2, rows[2]}});
  }

  const auto width = static_cast<std::size_t>(settings_.model_width);
  std::copy_n(byte_embedding_.begin() + static_cast<std::ptrdiff_t>(byte * width), width, thought_.begin());
  std::vector<float> normalized(width);
  std::vector<float> result(width);
  run_block(0, 0, normalized, result);
  if (has_context_memory_) {
    const torch::Tensor rows = pages_.finish_read(context_read);
    const torch::Tensor summed = rows.sum(0).contiguous();
    context_projection_.multiply(summed.data_ptr<float>(), result.data(), workers_);
    add_into(thought_, result);
  }
  for (std::int64_t index = 1; index < settings_.loop_first_block; ++index) {
    run_block(index, 0, normalized, result);
  }
  const std::int64_t passes_run = run_looped_core(normalized, result);
  copy_last_pass_to_skipped_passes(passes_run);
  loop_passes_run_ += passes_run;
  for (std::int64_t index = settings_.loop_last_block + 1; index < settings_.layer_count; ++index) {
    run_block(index, 0, normalized, result);
  }
  rms_norm(thought_, final_norm_, normalized);
  byte_head_.multiply(normalized.data(), scores_.data(), workers_);

  byte_before_previous_ = previous_byte_;
  previous_byte_ = byte;
  ++position_;
  return scores_;
}

void ChatEngine::run_block(std::int64_t index, std::size_t pass, std::vector<float>& normalized, std::vector<float>& result) {
  Block& block = blocks_[static_cast<std::size_t>(index)];
  rms_norm(thought_, block.attention_norm, normalized);
  run_attention(block, block.caches[pass], normalized, result);
  add_into(thought_, result);
  rms_norm(thought_, block.mixing_norm, normalized);
  if (block.uses_memory) {
    run_memory(block, normalized, result);
  } else {
    run_workbench(block, normalized, result);
  }
  add_into(thought_, result);
}

std::int64_t ChatEngine::run_looped_core(std::vector<float>& normalized, std::vector<float>& result) {
  const std::vector<float> loop_entry = thought_;
  std::vector<float> before_pass(thought_.size());
  std::vector<float> both(2 * thought_.size());
  std::vector<float> normalized_entry(thought_.size());
  if (has_loop_input_) {
    rms_norm(loop_entry, loop_entry_norm_, normalized_entry);
  }
  std::int64_t passes_run = 0;
  while (passes_run < settings_.loop_passes) {
    before_pass = thought_;
    if (has_loop_input_) {
      rms_norm(thought_, loop_state_norm_, normalized);
      std::copy(normalized.begin(), normalized.end(), both.begin());
      std::copy(normalized_entry.begin(), normalized_entry.end(), both.begin() + static_cast<std::ptrdiff_t>(thought_.size()));
      loop_input_.multiply(both.data(), result.data(), workers_);
      add_into(thought_, result);
    }
    for (std::int64_t index = settings_.loop_first_block; index <= settings_.loop_last_block; ++index) {
      run_block(index, static_cast<std::size_t>(passes_run), normalized, result);
    }
    ++passes_run;
    if (relative_change(before_pass, thought_) < loop_exit_change_) {
      break;
    }
  }
  return passes_run;
}

// A byte that stopped early has no keys on the passes it skipped; later
// bytes on those passes see its last pass instead (the recurrent-depth
// models' cache sharing, docs/PRIOR_WORK.md).
void ChatEngine::copy_last_pass_to_skipped_passes(std::int64_t passes_run) {
  const std::int64_t context = settings_.context_bytes;
  const std::int64_t slot = position_ % context;
  const auto last_pass = static_cast<std::size_t>(passes_run - 1);
  for (std::int64_t index = settings_.loop_first_block; index <= settings_.loop_last_block; ++index) {
    Block& block = blocks_[static_cast<std::size_t>(index)];
    const AttentionCache& source = block.caches[last_pass];
    for (std::int64_t pass = passes_run; pass < settings_.loop_passes; ++pass) {
      AttentionCache& target = block.caches[static_cast<std::size_t>(pass)];
      for (std::int64_t head = 0; head < settings_.attention_heads; ++head) {
        const std::int64_t offset = (head * context + slot) * head_width_;
        std::copy_n(source.keys.begin() + offset, head_width_, target.keys.begin() + offset);
        std::copy_n(source.values.begin() + offset, head_width_, target.values.begin() + offset);
      }
    }
  }
}

void ChatEngine::run_attention(Block& block, AttentionCache& cache, const std::vector<float>& normalized,
                               std::vector<float>& result) {
  const std::int64_t width = settings_.model_width;
  const std::int64_t heads = settings_.attention_heads;
  const std::int64_t context = settings_.context_bytes;
  const std::int64_t half = head_width_ / 2;
  std::vector<float> parts(static_cast<std::size_t>(3 * width));  // query, key, value, each [heads][head_width]
  block.query_key_value.multiply(normalized.data(), parts.data(), workers_);

  // Rotary positions depend only on the distance between bytes, so byte
  // numbers can keep growing while the ring keeps the newest context_bytes
  // bytes: no distance is ever longer than in training. Angles are computed
  // in 64-bit because byte numbers grow without limit.
  std::vector<float> cosine(static_cast<std::size_t>(half));
  std::vector<float> sine(static_cast<std::size_t>(half));
  for (std::int64_t index = 0; index < half; ++index) {
    const double angle = rotary_frequencies_[static_cast<std::size_t>(index)] * static_cast<double>(position_);
    cosine[static_cast<std::size_t>(index)] = static_cast<float>(std::cos(angle));
    sine[static_cast<std::size_t>(index)] = static_cast<float>(std::sin(angle));
  }
  const auto rotate_in_place = [&](float* vector) {
    for (std::int64_t index = 0; index < half; ++index) {
      const float first = vector[index];
      const float second = vector[index + half];
      vector[index] = first * cosine[static_cast<std::size_t>(index)] - second * sine[static_cast<std::size_t>(index)];
      vector[index + half] = first * sine[static_cast<std::size_t>(index)] + second * cosine[static_cast<std::size_t>(index)];
    }
  };

  const std::int64_t slot = position_ % context;
  const std::int64_t filled = std::min(position_ + 1, context);
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_width_));
  std::vector<float> attended(static_cast<std::size_t>(width), 0.0F);
  const auto attend_heads = [&](std::int64_t first_head, std::int64_t last_head) {
    std::vector<float> scores(static_cast<std::size_t>(filled));
    for (std::int64_t head = first_head; head < last_head; ++head) {
      float* query = parts.data() + head * head_width_;
      float* key = parts.data() + width + head * head_width_;
      const float* value = parts.data() + 2 * width + head * head_width_;
      rotate_in_place(query);
      rotate_in_place(key);
      float* head_keys = cache.keys.data() + head * context * head_width_;
      float* head_values = cache.values.data() + head * context * head_width_;
      std::copy_n(key, head_width_, head_keys + slot * head_width_);
      std::copy_n(value, head_width_, head_values + slot * head_width_);

      // Every cached byte is earlier than this one, so no mask is needed, and
      // the order of slots in the ring does not matter.
      multiply_rows_by_vector(head_keys, filled, head_width_, query, scores.data());
      for (float& score : scores) {
        score *= score_scale;
      }
      softmax(scores);
      add_weighted_rows(head_values, filled, head_width_, scores.data(), attended.data() + head * head_width_);
    }
  };
  workers_.split(heads, attend_heads);
  block.attention_output.multiply(attended.data(), result.data(), workers_);
}

std::vector<PageAddress> ChatEngine::find_memory_slots(const Block& block, const std::vector<float>& query,
                                                       std::vector<float>& weights) const {
  const std::int64_t keys_per_half = settings_.memory_keys_per_half;
  const std::int64_t key_width = settings_.memory_key_width;
  const std::int64_t top_k = settings_.memory_top_k;
  std::vector<PageAddress> slots;
  weights.clear();
  for (std::int64_t head = 0; head < settings_.memory_heads; ++head) {
    // Search each half-key table on its own, then the k * k combinations of
    // the best halves (the same search as MemoryLayerImpl::find_reads).
    std::array<std::vector<float>, 2> half_scores;
    std::array<std::vector<std::int64_t>, 2> half_best;
    for (std::int64_t half = 0; half < 2; ++half) {
      const float* half_query = query.data() + (head * 2 + half) * key_width;
      const float* keys = block.half_keys.data() + (head * 2 + half) * keys_per_half * key_width;
      auto& scores = half_scores[static_cast<std::size_t>(half)];
      scores.resize(static_cast<std::size_t>(keys_per_half));
      multiply_rows_by_vector(keys, keys_per_half, key_width, half_query, scores.data());
      half_best[static_cast<std::size_t>(half)] = best_indices(scores, top_k);
    }
    std::vector<float> combined(static_cast<std::size_t>(top_k * top_k));
    for (std::int64_t first = 0; first < top_k; ++first) {
      for (std::int64_t second = 0; second < top_k; ++second) {
        const std::int64_t first_key = half_best[0][static_cast<std::size_t>(first)];
        const std::int64_t second_key = half_best[1][static_cast<std::size_t>(second)];
        combined[static_cast<std::size_t>(first * top_k + second)] =
            half_scores[0][static_cast<std::size_t>(first_key)] + half_scores[1][static_cast<std::size_t>(second_key)];
      }
    }
    std::vector<float> head_weights;
    for (const std::int64_t pick : best_indices(combined, top_k)) {
      const std::int64_t first_key = half_best[0][static_cast<std::size_t>(pick / top_k)];
      const std::int64_t second_key = half_best[1][static_cast<std::size_t>(pick % top_k)];
      slots.push_back(PageAddress{block.memory_table, first_key * keys_per_half + second_key});
      head_weights.push_back(combined[static_cast<std::size_t>(pick)]);
    }
    softmax(head_weights);
    weights.insert(weights.end(), head_weights.begin(), head_weights.end());
  }
  return slots;
}

void ChatEngine::run_memory(const Block& block, const std::vector<float>& normalized, std::vector<float>& result) {
  const auto width = static_cast<std::size_t>(settings_.model_width);
  std::vector<float> query(static_cast<std::size_t>(block.memory_query.rows()));
  block.memory_query.multiply(normalized.data(), query.data(), workers_);
  std::vector<float> weights;
  const std::vector<PageAddress> slots = find_memory_slots(block, query, weights);
  PendingRead pending = pages_.start_read(slots);
  const torch::Tensor rows = pages_.finish_read(pending);
  const float* row_values = rows.data_ptr<float>();

  std::vector<float> memory(width, 0.0F);
  add_weighted_rows(row_values, static_cast<std::int64_t>(slots.size()), static_cast<std::int64_t>(width), weights.data(),
                    memory.data());
  std::vector<float> gate(width);
  block.memory_gate.multiply(normalized.data(), gate.data(), workers_);
  for (std::size_t index = 0; index < width; ++index) {
    gate[index] = silu(gate[index]) * memory[index];
  }
  block.memory_output.multiply(gate.data(), result.data(), workers_);
}

void ChatEngine::run_workbench(const Block& block, const std::vector<float>& normalized, std::vector<float>& result) {
  std::vector<float> expanded(static_cast<std::size_t>(block.expand.rows()));
  block.expand.multiply(normalized.data(), expanded.data(), workers_);
  for (float& value : expanded) {
    value = gelu(value);
  }
  block.contract.multiply(expanded.data(), result.data(), workers_);
}

}  // namespace localmind
