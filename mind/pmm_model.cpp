#include "mind/pmm_model.h"

#include <algorithm>
#include <cmath>
#include <set>

#include <ATen/autocast_mode.h>

namespace localmind {

namespace {

// Small normal initialization, as in GPT-style networks.
constexpr double kInitialWeightSpread = 0.02;
constexpr double kTernaryScaleFloor = 1e-5;
// Knuth's multiplicative hash constant: spreads three-byte contexts evenly
// over the hashed table's rows.
constexpr std::int64_t kContextHashMultiplier = 2654435761;
constexpr std::int64_t kTwoByteContexts = kByteValues * kByteValues;

namespace F = torch::nn::functional;

torch::Tensor rotate(const torch::Tensor& input, const torch::Tensor& cosine, const torch::Tensor& sine) {
  const std::int64_t half = input.size(-1) / 2;
  const torch::Tensor first = input.slice(-1, 0, half);
  const torch::Tensor second = input.slice(-1, half, input.size(-1));
  return torch::cat({first * cosine - second * sine, first * sine + second * cosine}, -1);
}

}  // namespace

torch::Tensor causal_attention(const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value) {
  // LibTorch's general scaled_dot_product_attention first checks which
  // kernel is fastest, and that check calls into cuDNN, which LibTorch's
  // download does not fully include (see mind/device.h). So the kernel is
  // chosen here: memory-efficient attention on the graphics card (it runs on
  // the RTX 2060), and the plain version on the CPU.
  if (query.is_cuda()) {
    // This internal kernel does not check its inputs share one type, and in
    // 16-bit training they do not (rotation makes query and key 32-bit), so
    // all three are given the type 16-bit training computes in.
    const torch::ScalarType compute_type =
        at::autocast::is_autocast_enabled(at::kCUDA) ? at::autocast::get_autocast_dtype(at::kCUDA) : query.scalar_type();
    // The log-sum-exp is only needed to compute gradients.
    const bool needs_gradients = torch::GradMode::is_enabled() &&
                                 (query.requires_grad() || key.requires_grad() || value.requires_grad());
    return std::get<0>(at::_scaled_dot_product_efficient_attention(
        query.to(compute_type), key.to(compute_type), value.to(compute_type), /*attn_bias=*/std::nullopt, needs_gradients,
        /*dropout_p=*/0.0, /*is_causal=*/true));
  }
  return std::get<0>(at::_scaled_dot_product_attention_math(query, key, value, /*attn_mask=*/std::nullopt,
                                                            /*dropout_p=*/0.0, /*is_causal=*/true));
}

TernaryLinearImpl::TernaryLinearImpl(std::int64_t input_width, std::int64_t output_width, bool ternary)
    : ternary_(ternary) {
  weight_ = register_parameter("weight", torch::randn({output_width, input_width}) * kInitialWeightSpread);
}

torch::Tensor TernaryLinearImpl::effective_weight() const {
  if (!ternary_) {
    return weight_;
  }
  const torch::Tensor scale = weight_.abs().mean().clamp_min(kTernaryScaleFloor);
  const torch::Tensor ternary = (weight_ / scale).round().clamp(-1, 1) * scale;
  // Forward uses exactly the ternary weight (weight - weight.detach() is exactly
  // zero); the gradient flows straight through to the full-precision weight.
  // Writing it as weight + (ternary - weight).detach() would round to values
  // near, but not exactly, the three ternary values.
  return ternary.detach() + (weight_ - weight_.detach());
}

torch::Tensor TernaryLinearImpl::forward(const torch::Tensor& input) {
  return F::linear(input, effective_weight());
}

RmsNormImpl::RmsNormImpl(std::int64_t width) {
  scale_ = register_parameter("scale", torch::ones({width}));
}

torch::Tensor RmsNormImpl::forward(const torch::Tensor& input) {
  const torch::Tensor mean_square = input.pow(2).mean(-1, true);
  return input * torch::rsqrt(mean_square + kRmsNormEpsilon) * scale_;
}

AttentionImpl::AttentionImpl(const ModelSettings& settings)
    : head_count_(settings.attention_heads), head_width_(settings.model_width / settings.attention_heads) {
  query_key_value_ = register_module(
      "query_key_value", TernaryLinear(settings.model_width, 3 * settings.model_width, settings.ternary_weights));
  output_ = register_module("output", TernaryLinear(settings.model_width, settings.model_width, settings.ternary_weights));

  const std::int64_t half = head_width_ / 2;
  const torch::Tensor frequencies =
      torch::pow(kRotaryBase, -torch::arange(0, half, torch::kFloat32) / static_cast<double>(half));
  const torch::Tensor positions = torch::arange(0, settings.context_bytes, torch::kFloat32);
  const torch::Tensor angles = torch::outer(positions, frequencies);
  rotary_cosine_ = register_buffer("rotary_cosine", angles.cos());
  rotary_sine_ = register_buffer("rotary_sine", angles.sin());
}

torch::Tensor AttentionImpl::forward(const torch::Tensor& input) {
  const std::int64_t batch = input.size(0);
  const std::int64_t time = input.size(1);
  const torch::Tensor parts =
      query_key_value_->forward(input).view({batch, time, 3, head_count_, head_width_}).permute({2, 0, 3, 1, 4});
  const torch::Tensor cosine = rotary_cosine_.slice(0, 0, time);
  const torch::Tensor sine = rotary_sine_.slice(0, 0, time);
  const torch::Tensor query = rotate(parts[0], cosine, sine);
  const torch::Tensor key = rotate(parts[1], cosine, sine);
  const torch::Tensor value = parts[2];
  const torch::Tensor attended = causal_attention(query, key, value);
  const torch::Tensor merged = attended.transpose(1, 2).reshape({batch, time, head_count_ * head_width_});
  return output_->forward(merged);
}

MemoryLayerImpl::MemoryLayerImpl(const ModelSettings& settings)
    : keys_per_half_(settings.memory_keys_per_half),
      key_width_(settings.memory_key_width),
      head_count_(settings.memory_heads),
      top_k_(settings.memory_top_k) {
  const std::int64_t width = settings.model_width;
  query_ = register_module("query", TernaryLinear(width, head_count_ * 2 * key_width_, settings.ternary_weights));
  gate_ = register_module("gate", TernaryLinear(width, width, settings.ternary_weights));
  output_ = register_module("output", TernaryLinear(width, width, settings.ternary_weights));
  half_keys_ = register_parameter(
      "half_keys", torch::randn({head_count_, 2, keys_per_half_, key_width_}) / std::sqrt(static_cast<double>(key_width_)));
  values_ = register_parameter(
      "values", torch::randn({settings.memory_slot_count(), width}) / std::sqrt(static_cast<double>(width)));
}

MemoryReads MemoryLayerImpl::find_reads(const torch::Tensor& input) {
  const std::int64_t batch = input.size(0);
  const std::int64_t time = input.size(1);
  const torch::Tensor query = query_->forward(input).view({batch, time, head_count_, 2, key_width_});

  // Search each half-key table on its own: k best of n, twice, instead of
  // comparing against all n * n slots.
  const torch::Tensor scores_first = torch::einsum("bthd,hnd->bthn", {query.select(3, 0), half_keys_.select(1, 0)});
  const torch::Tensor scores_second = torch::einsum("bthd,hnd->bthn", {query.select(3, 1), half_keys_.select(1, 1)});
  const auto [best_first, index_first] = scores_first.topk(top_k_, -1);
  const auto [best_second, index_second] = scores_second.topk(top_k_, -1);

  // The k * k combinations of the best halves contain the best k full slots.
  const torch::Tensor combined = (best_first.unsqueeze(-1) + best_second.unsqueeze(-2)).flatten(-2);
  const auto [best_scores, best_combination] = combined.topk(top_k_, -1);
  const torch::Tensor row = best_combination.div(top_k_, "floor");
  const torch::Tensor column = best_combination.remainder(top_k_);

  MemoryReads reads;
  reads.slots = index_first.gather(-1, row) * keys_per_half_ + index_second.gather(-1, column);
  reads.weights = torch::softmax(best_scores, -1);
  return reads;
}

torch::Tensor MemoryLayerImpl::forward(const torch::Tensor& input) {
  const std::int64_t batch = input.size(0);
  const std::int64_t time = input.size(1);
  const std::int64_t width = input.size(2);
  const MemoryReads reads = find_reads(input);

  // embedding_bag reads only the chosen rows and gives the values a sparse
  // gradient, so training touches only the slots that were read.
  const torch::Tensor blended = F::embedding_bag(
      reads.slots.reshape({-1, top_k_}), values_,
      F::EmbeddingBagFuncOptions().mode(torch::kSum).sparse(true).per_sample_weights(reads.weights.reshape({-1, top_k_})));
  const torch::Tensor memory = blended.view({batch, time, head_count_, width}).sum(2);
  return output_->forward(torch::silu(gate_->forward(input)) * memory);
}

std::array<std::int64_t, 3> context_rows(std::uint8_t current, std::uint8_t previous, std::uint8_t before,
                                         std::int64_t order3_rows) {
  const std::int64_t two_bytes = static_cast<std::int64_t>(previous) * kByteValues + current;
  const std::int64_t three_bytes = static_cast<std::int64_t>(before) * kTwoByteContexts + two_bytes;
  return {current, two_bytes, (three_bytes * kContextHashMultiplier) % order3_rows};
}

ContextMemoryImpl::ContextMemoryImpl(const ModelSettings& settings) : order3_rows_(settings.context_memory_rows) {
  const double spread = 1.0 / std::sqrt(static_cast<double>(kByteValues));
  order1_ = register_parameter("order1", torch::randn({kByteValues, kByteValues}) * spread);
  order2_ = register_parameter("order2", torch::randn({kTwoByteContexts, kByteValues}) * spread);
  order3_ = register_parameter("order3", torch::randn({order3_rows_, kByteValues}) * spread);
  projection_ = register_module("projection", TernaryLinear(kByteValues, settings.model_width, settings.ternary_weights));
}

std::array<torch::Tensor, 3> ContextMemoryImpl::rows(const torch::Tensor& bytes) const {
  // Shift right by one and two bytes; the start of a window reads as zero
  // bytes, the same as context_rows() at the start of a chat.
  const std::int64_t time = bytes.size(1);
  const torch::Tensor previous = torch::constant_pad_nd(bytes, {1, 0}, 0).slice(1, 0, time);
  const torch::Tensor before = torch::constant_pad_nd(bytes, {2, 0}, 0).slice(1, 0, time);
  const torch::Tensor two_bytes = previous * kByteValues + bytes;
  const torch::Tensor three_bytes = before * kTwoByteContexts + two_bytes;
  return {bytes, two_bytes, (three_bytes * kContextHashMultiplier).remainder(order3_rows_)};
}

torch::Tensor ContextMemoryImpl::forward(const torch::Tensor& bytes) {
  const std::array<torch::Tensor, 3> addresses = rows(bytes);
  const auto sparse = F::EmbeddingFuncOptions().sparse(true);
  const torch::Tensor summed = F::embedding(addresses[0], order1_, sparse) + F::embedding(addresses[1], order2_, sparse) +
                               F::embedding(addresses[2], order3_, sparse);
  return project(summed);
}

torch::Tensor ContextMemoryImpl::project(const torch::Tensor& summed_rows) { return projection_->forward(summed_rows); }

WorkbenchImpl::WorkbenchImpl(const ModelSettings& settings) {
  expand_ = register_module("expand", TernaryLinear(settings.model_width, settings.workbench_width, settings.ternary_weights));
  contract_ = register_module("contract", TernaryLinear(settings.workbench_width, settings.model_width, settings.ternary_weights));
}

torch::Tensor WorkbenchImpl::forward(const torch::Tensor& input) {
  return contract_->forward(torch::gelu(expand_->forward(input)));
}

BlockImpl::BlockImpl(const ModelSettings& settings, bool uses_memory) {
  attention_norm_ = register_module("attention_norm", RmsNorm(settings.model_width));
  attention_ = register_module("attention", Attention(settings));
  mixing_norm_ = register_module("mixing_norm", RmsNorm(settings.model_width));
  if (uses_memory) {
    memory_ = register_module("memory", MemoryLayer(settings));
  } else {
    workbench_ = register_module("workbench", Workbench(settings));
  }
}

torch::Tensor BlockImpl::forward(const torch::Tensor& input) {
  const torch::Tensor after_attention = input + attention_->forward(attention_norm_->forward(input));
  const torch::Tensor normalized = mixing_norm_->forward(after_attention);
  if (uses_memory()) {
    return after_attention + memory_->forward(normalized);
  }
  return after_attention + workbench_->forward(normalized);
}

PmmModelImpl::PmmModelImpl(const ModelSettings& settings) : settings_(settings) {
  validate_model_settings(settings);
  byte_embedding_ = register_parameter("byte_embedding", torch::randn({kByteValues, settings.model_width}) * kInitialWeightSpread);
  blocks_ = register_module("blocks", torch::nn::ModuleList());
  for (std::int64_t layer = 0; layer < settings.layer_count; ++layer) {
    const bool uses_memory =
        std::find(settings.memory_layers.begin(), settings.memory_layers.end(), layer) != settings.memory_layers.end();
    blocks_->push_back(Block(settings, uses_memory));
  }
  if (settings.context_memory_rows > 0) {
    context_memory_ = register_module("context_memory", ContextMemory(settings));
  }
  if (settings.loop_passes > 1) {
    loop_state_norm_ = register_module("loop_state_norm", RmsNorm(settings.model_width));
    loop_entry_norm_ = register_module("loop_entry_norm", RmsNorm(settings.model_width));
    loop_input_ =
        register_module("loop_input", TernaryLinear(2 * settings.model_width, settings.model_width, settings.ternary_weights));
  }
  final_norm_ = register_module("final_norm", RmsNorm(settings.model_width));
  byte_head_ = register_module("byte_head", TernaryLinear(settings.model_width, kByteValues, settings.ternary_weights));
}

torch::Tensor PmmModelImpl::forward(const torch::Tensor& inputs) { return forward(inputs, settings_.loop_passes); }

torch::Tensor PmmModelImpl::forward(const torch::Tensor& inputs, std::int64_t passes) {
  if (passes < 1 || passes > settings_.loop_passes) {
    throw std::invalid_argument("passes must be between 1 and loop_passes");
  }
  const auto run_block = [&](const torch::Tensor& state, std::int64_t index) {
    return blocks_[static_cast<std::size_t>(index)]->as<BlockImpl>()->forward(state);
  };
  torch::Tensor state = byte_embedding_.index_select(0, inputs.reshape({-1})).view({inputs.size(0), inputs.size(1), -1});
  state = run_block(state, 0);
  // The context memory joins after the first block, so in chat its SSD
  // reads overlap the first block's work (mind/chat_engine.cpp).
  if (context_memory_) {
    state = state + context_memory_->forward(inputs);
  }
  for (std::int64_t index = 1; index < settings_.loop_first_block; ++index) {
    state = run_block(state, index);
  }
  const torch::Tensor loop_entry = state;
  for (std::int64_t pass = 0; pass < passes; ++pass) {
    if (loop_input_) {
      const torch::Tensor both = torch::cat({loop_state_norm_->forward(state), loop_entry_norm_->forward(loop_entry)}, -1);
      state = state + loop_input_->forward(both);
    }
    for (std::int64_t index = settings_.loop_first_block; index <= settings_.loop_last_block; ++index) {
      state = run_block(state, index);
    }
  }
  for (std::int64_t index = settings_.loop_last_block + 1; index < settings_.layer_count; ++index) {
    state = run_block(state, index);
  }
  return byte_head_->forward(final_norm_->forward(state));
}

void PmmModelImpl::drop_page_memory_from_ram() {
  torch::NoGradGuard no_gradient;
  for (torch::Tensor table : memory_values()) {
    table.set_(torch::empty({0}, table.options()));
  }
}

std::vector<std::array<std::int64_t, 2>> PmmModelImpl::page_table_shapes() const {
  std::vector<std::array<std::int64_t, 2>> shapes;
  for (std::size_t index = 0; index < memory_layers().size(); ++index) {
    shapes.push_back({settings_.memory_slot_count(), settings_.model_width});
  }
  if (context_memory_) {
    shapes.push_back({kByteValues, kByteValues});
    shapes.push_back({kTwoByteContexts, kByteValues});
    shapes.push_back({settings_.context_memory_rows, kByteValues});
  }
  return shapes;
}

std::vector<MemoryLayer> PmmModelImpl::memory_layers() const {
  std::vector<MemoryLayer> layers;
  for (const auto& block : *blocks_) {
    const auto* typed = block->as<BlockImpl>();
    if (typed->uses_memory()) {
      layers.push_back(typed->memory());
    }
  }
  return layers;
}

std::vector<torch::Tensor> PmmModelImpl::memory_values() const {
  std::vector<torch::Tensor> values;
  for (const auto& layer : memory_layers()) {
    values.push_back(layer->values());
  }
  if (context_memory_) {
    for (const torch::Tensor& table : context_memory_->tables()) {
      values.push_back(table);
    }
  }
  return values;
}

std::vector<torch::Tensor> PmmModelImpl::dense_parameters() const {
  std::set<const void*> page_memory;
  for (const torch::Tensor& table : memory_values()) {
    page_memory.insert(table.unsafeGetTensorImpl());
  }
  std::vector<torch::Tensor> dense;
  for (const torch::Tensor& parameter : parameters()) {
    if (page_memory.count(parameter.unsafeGetTensorImpl()) == 0) {
      dense.push_back(parameter);
    }
  }
  return dense;
}

}  // namespace localmind
