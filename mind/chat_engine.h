#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "mind/cpu_math.h"
#include "mind/page_store.h"
#include "mind/pmm_model.h"
#include "mind/ternary_kernel.h"

namespace localmind {

// A weight matrix as chat uses it: packed 1.58-bit when the model is
// ternary, plain 32-bit floats otherwise (the normal network of the
// comparison).
class EngineMatrix {
 public:
  EngineMatrix() = default;
  EngineMatrix(const torch::Tensor& weight, bool ternary);
  // Large matrices are shared out between the workers' threads.
  void multiply(const float* input, float* output, CpuWorkers& workers) const;
  std::int64_t rows() const { return rows_; }

 private:
  std::int64_t rows_ = 0;
  std::int64_t columns_ = 0;
  std::shared_ptr<PackedTernaryMatrix> packed_;
  std::vector<float> values_;
};

// Chat on the CPU, one byte per step (outline PART 2), in plain C++ instead
// of LibTorch: LibTorch spends a few microseconds on each of the ~1,200
// small operations a single byte needs, which alone caps chat far below
// 80 words per second. Earlier bytes come from a ring of cached attention
// keys and values; every page row is read from the SSD through `pages`.
// The math is the same as PmmModel::forward (tests compare the two).
class ChatEngine {
 public:
  // Copies the dense weights out of model; page tables stay on the SSD.
  // thread_count CPU threads share the work of each byte. The looped core
  // stops early once a pass changes the thought by less than
  // loop_exit_change (relative size); 0 always runs every pass.
  ChatEngine(PmmModel& model, PageStore& pages, int thread_count, double loop_exit_change);

  // Feeds one byte; returns the scores (256) for the byte after it.
  const std::vector<float>& step(std::uint8_t byte);
  std::int64_t position() const { return position_; }
  // Looped-core passes run so far, over all bytes.
  std::int64_t loop_passes_run() const { return loop_passes_run_; }

 private:
  // A ring of the newest context_bytes attention keys and values: byte
  // number p is in slot p % context_bytes. [heads][context_bytes][head_width].
  struct AttentionCache {
    std::vector<float> keys;
    std::vector<float> values;
  };

  struct Block {
    std::vector<float> attention_norm;
    std::vector<float> mixing_norm;
    EngineMatrix query_key_value;
    EngineMatrix attention_output;
    // One cache per pass: a looped block sees each earlier byte as it was
    // on the same pass, as in training.
    std::vector<AttentionCache> caches;
    bool uses_memory = false;
    std::size_t memory_table = 0;
    EngineMatrix memory_query;
    EngineMatrix memory_gate;
    EngineMatrix memory_output;
    std::vector<float> half_keys;  // [heads][2][keys_per_half][key_width]
    EngineMatrix expand;
    EngineMatrix contract;
  };

  void run_block(std::int64_t index, std::size_t pass, std::vector<float>& normalized, std::vector<float>& result);
  // Returns how many passes ran.
  std::int64_t run_looped_core(std::vector<float>& normalized, std::vector<float>& result);
  void copy_last_pass_to_skipped_passes(std::int64_t passes_run);
  void run_attention(Block& block, AttentionCache& cache, const std::vector<float>& normalized, std::vector<float>& result);
  void run_memory(const Block& block, const std::vector<float>& normalized, std::vector<float>& result);
  void run_workbench(const Block& block, const std::vector<float>& normalized, std::vector<float>& result);
  std::vector<PageAddress> find_memory_slots(const Block& block, const std::vector<float>& query,
                                             std::vector<float>& weights) const;

  ModelSettings settings_;
  PageStore& pages_;
  CpuWorkers workers_;
  double loop_exit_change_ = 0.0;
  std::int64_t head_width_ = 0;
  std::vector<float> byte_embedding_;  // [256][width]
  std::vector<Block> blocks_;
  bool has_context_memory_ = false;
  std::size_t first_context_table_ = 0;
  EngineMatrix context_projection_;
  bool has_loop_input_ = false;
  std::vector<float> loop_state_norm_;
  std::vector<float> loop_entry_norm_;
  EngineMatrix loop_input_;
  std::vector<float> final_norm_;
  EngineMatrix byte_head_;
  std::vector<double> rotary_frequencies_;

  std::int64_t position_ = 0;
  std::int64_t loop_passes_run_ = 0;
  std::uint8_t previous_byte_ = 0;  // zero before the first byte, as at the start of a training window
  std::uint8_t byte_before_previous_ = 0;
  std::vector<float> thought_;
  std::vector<float> scores_;
};

}  // namespace localmind
