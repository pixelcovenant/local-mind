#pragma once

#include <cstdint>
#include <vector>

#include <ATen/autocast_mode.h>
#include <torch/torch.h>

namespace localmind {

// Dynamic loss scaling for 16-bit training. Small gradients round to zero in
// 16-bit, so the loss is multiplied by a large scale before backward and
// the gradients are divided by it again before the optimizers step. When a
// gradient overflows, that step is skipped and the scale halves; after
// growth_steps good steps in a row it doubles.
class LossScaler {
 public:
  LossScaler(double start_scale, std::int64_t growth_steps);

  torch::Tensor scale(const torch::Tensor& loss) const { return loss * scale_; }

  // Divides every gradient (dense or sparse) by the scale. Returns false,
  // and halves the scale, if any gradient is infinite or not a number: the
  // caller must then skip the optimizer step.
  bool unscale_and_check(const std::vector<torch::Tensor>& parameters);

  double current_scale() const { return scale_; }
  std::int64_t skipped_steps() const { return skipped_steps_; }

 private:
  double scale_ = 0.0;
  std::int64_t growth_steps_ = 0;
  std::int64_t good_steps_in_a_row_ = 0;
  std::int64_t skipped_steps_ = 0;
};


// Runs the forward pass in 16-bit where that is safe (matrix products) and
// in 32-bit elsewhere (sums, softmax, the loss), the same split as
// PyTorch's autocast, which this switches on (graphics card only).
class HalfPrecisionScope {
 public:
  explicit HalfPrecisionScope(bool enabled) : enabled_(enabled) {
    if (!enabled_) {
      return;
    }
    at::autocast::set_autocast_dtype(at::kCUDA, at::kHalf);
    at::autocast::set_autocast_enabled(at::kCUDA, true);
    at::autocast::increment_nesting();
  }
  ~HalfPrecisionScope() {
    if (!enabled_) {
      return;
    }
    if (at::autocast::decrement_nesting() == 0) {
      at::autocast::clear_cache();
    }
    at::autocast::set_autocast_enabled(at::kCUDA, false);
  }
  HalfPrecisionScope(const HalfPrecisionScope&) = delete;
  HalfPrecisionScope& operator=(const HalfPrecisionScope&) = delete;

 private:
  bool enabled_ = false;
};

}  // namespace localmind
