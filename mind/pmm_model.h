#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <torch/torch.h>

#include "mind/settings.h"

namespace localmind {

inline constexpr std::int64_t kByteValues = 256;
inline constexpr double kRmsNormEpsilon = 1e-6;
inline constexpr double kRotaryBase = 10000.0;

// Causal attention over [batch, heads, time, width] tensors: each position
// sees only itself and earlier positions.
torch::Tensor causal_attention(const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value);

// A linear layer that can train with 1.58-bit weights (-1, 0 or +1 times one
// scale, as in BitNet b1.58). The full-precision weight is kept for training;
// the forward pass uses the ternary weight, and gradients pass straight
// through the rounding.
class TernaryLinearImpl : public torch::nn::Module {
 public:
  TernaryLinearImpl(std::int64_t input_width, std::int64_t output_width, bool ternary);
  torch::Tensor forward(const torch::Tensor& input);
  torch::Tensor effective_weight() const;
  torch::Tensor weight() const { return weight_; }

 private:
  torch::Tensor weight_;
  bool ternary_ = false;
};
TORCH_MODULE(TernaryLinear);

class RmsNormImpl : public torch::nn::Module {
 public:
  explicit RmsNormImpl(std::int64_t width);
  torch::Tensor forward(const torch::Tensor& input);

 private:
  torch::Tensor scale_;
};
TORCH_MODULE(RmsNorm);

// Causal self-attention with rotary positions: the "recent context" of the
// thinking loop (outline PART 2, step 4).
class AttentionImpl : public torch::nn::Module {
 public:
  explicit AttentionImpl(const ModelSettings& settings);
  torch::Tensor forward(const torch::Tensor& input);

 private:
  std::int64_t head_count_ = 0;
  std::int64_t head_width_ = 0;
  TernaryLinear query_key_value_{nullptr};
  TernaryLinear output_{nullptr};
  torch::Tensor rotary_cosine_;
  torch::Tensor rotary_sine_;
};
TORCH_MODULE(Attention);

// Which page-memory slots a memory layer reads for each position, and how
// much each one counts.
struct MemoryReads {
  torch::Tensor slots;    // int64 [batch, time, heads, top_k], each in [0, slot_count)
  torch::Tensor weights;  // float [batch, time, heads, top_k], each head's weights sum to 1
};

// A layer of the page memory: product-key addressing finds a few slots, and
// their values are blended into the thinking state. The values tensor is the
// page memory; its gradient is sparse (only the slots that were read).
class MemoryLayerImpl : public torch::nn::Module {
 public:
  explicit MemoryLayerImpl(const ModelSettings& settings);
  torch::Tensor forward(const torch::Tensor& input);
  MemoryReads find_reads(const torch::Tensor& input);
  torch::Tensor values() const { return values_; }

 private:
  std::int64_t keys_per_half_ = 0;
  std::int64_t key_width_ = 0;
  std::int64_t head_count_ = 0;
  std::int64_t top_k_ = 0;
  TernaryLinear query_{nullptr};
  TernaryLinear gate_{nullptr};
  TernaryLinear output_{nullptr};
  torch::Tensor half_keys_;  // [heads, 2, keys_per_half, key_width]
  torch::Tensor values_;     // [keys_per_half^2, model_width]
};
TORCH_MODULE(MemoryLayer);

// The page rows a context memory reads for one position: the current byte
// alone, the last two bytes, and the last three bytes (hashed into
// order3_rows rows).
std::array<std::int64_t, 3> context_rows(std::uint8_t current, std::uint8_t previous, std::uint8_t before,
                                         std::int64_t order3_rows);

// Page memory addressed by the input bytes themselves rather than by the
// thinking state (as in DeepSeek's Engram, docs/PRIOR_WORK.md). Because the
// address is known as soon as a byte arrives, chat starts reading these
// pages from the SSD before the first block runs (mind/chat_engine.h). Each row holds a score
// for each possible next byte; the hand-set start fills the rows by
// counting (mind/hand_set_start.h).
class ContextMemoryImpl : public torch::nn::Module {
 public:
  explicit ContextMemoryImpl(const ModelSettings& settings);

  // bytes: int64 [batch, time]; returns [batch, time, width].
  torch::Tensor forward(const torch::Tensor& bytes);
  // The rows read for every position: three int64 [batch, time] tensors.
  std::array<torch::Tensor, 3> rows(const torch::Tensor& bytes) const;
  // Turns summed rows [..., 256] into the thinking state's width.
  torch::Tensor project(const torch::Tensor& summed_rows);

  std::vector<torch::Tensor> tables() const { return {order1_, order2_, order3_}; }
  TernaryLinear projection() const { return projection_; }
  std::int64_t order3_rows() const { return order3_rows_; }

 private:
  std::int64_t order3_rows_ = 0;
  torch::Tensor order1_;  // [256, 256]
  torch::Tensor order2_;  // [65536, 256]
  torch::Tensor order3_;  // [order3_rows, 256]
  TernaryLinear projection_{nullptr};
};
TORCH_MODULE(ContextMemory);

// The small dense "workbench" network of layers without page memory.
class WorkbenchImpl : public torch::nn::Module {
 public:
  explicit WorkbenchImpl(const ModelSettings& settings);
  torch::Tensor forward(const torch::Tensor& input);

 private:
  TernaryLinear expand_{nullptr};
  TernaryLinear contract_{nullptr};
};
TORCH_MODULE(Workbench);

class BlockImpl : public torch::nn::Module {
 public:
  BlockImpl(const ModelSettings& settings, bool uses_memory);
  torch::Tensor forward(const torch::Tensor& input);

  bool uses_memory() const { return !memory_.is_empty(); }
  MemoryLayer memory() const { return memory_; }

 private:
  RmsNorm attention_norm_{nullptr};
  Attention attention_{nullptr};
  RmsNorm mixing_norm_{nullptr};
  MemoryLayer memory_{nullptr};
  Workbench workbench_{nullptr};
};
TORCH_MODULE(Block);

class PmmModelImpl : public torch::nn::Module {
 public:
  explicit PmmModelImpl(const ModelSettings& settings);

  // inputs: int64 bytes [batch, time]; returns logits [batch, time, 256].
  // Runs the looped blocks loop_passes times.
  torch::Tensor forward(const torch::Tensor& inputs);
  // The same with the looped blocks run `passes` times (1 .. loop_passes);
  // training uses varying pass counts so every count works in chat.
  torch::Tensor forward(const torch::Tensor& inputs, std::int64_t passes);

  // Every page-memory table, trained by SparseRowAdagrad: the memory
  // layers' values in layer order, then the context memory's three tables.
  // Page files on the SSD use the same order (mind/page_store.h).
  std::vector<torch::Tensor> memory_values() const;
  // The shape of each table in memory_values(), from the settings alone.
  std::vector<std::array<std::int64_t, 2>> page_table_shapes() const;
  // Everything else, trained by AdamW.
  std::vector<torch::Tensor> dense_parameters() const;
  std::vector<MemoryLayer> memory_layers() const;
  ContextMemory context_memory() const { return context_memory_; }
  bool has_loop_input() const { return !loop_input_.is_empty(); }
  TernaryLinear byte_head() const { return byte_head_; }
  const ModelSettings& settings() const { return settings_; }

  // After the pages are written to page files, chat frees the copy in RAM.
  void drop_page_memory_from_ram();

 private:
  ModelSettings settings_;
  torch::Tensor byte_embedding_;
  torch::nn::ModuleList blocks_;
  ContextMemory context_memory_{nullptr};
  // Only with a looped core: before every pass the thought is mixed with
  // the state that entered the loop, so later passes keep seeing the input
  // (as in recurrent-depth models, docs/PRIOR_WORK.md).
  RmsNorm loop_state_norm_{nullptr};
  RmsNorm loop_entry_norm_{nullptr};
  TernaryLinear loop_input_{nullptr};
  RmsNorm final_norm_{nullptr};
  TernaryLinear byte_head_{nullptr};
};
TORCH_MODULE(PmmModel);

}  // namespace localmind
