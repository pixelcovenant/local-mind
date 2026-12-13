#include "mind/loss_scaler.h"

#include <cmath>
#include <stdexcept>

namespace localmind {

namespace {

constexpr double kScaleChangeFactor = 2.0;
// Below this the scale no longer helps; reaching it means the gradients
// themselves are broken, which must stop training rather than be hidden.
constexpr double kSmallestScale = 1.0;

torch::Tensor gradient_values(const torch::Tensor& gradient) {
  if (gradient.is_sparse()) {
    return gradient._values();
  }
  return gradient;
}

}  // namespace

LossScaler::LossScaler(double start_scale, std::int64_t growth_steps) : scale_(start_scale), growth_steps_(growth_steps) {
  if (start_scale < kSmallestScale || growth_steps <= 0) {
    throw std::invalid_argument("loss_scale_start must be at least 1 and loss_scale_growth_steps positive");
  }
}

bool LossScaler::unscale_and_check(const std::vector<torch::Tensor>& parameters) {
  torch::NoGradGuard no_gradient;
  // One sum over every gradient: a single infinity or NaN makes it non-finite,
  // and it costs one wait for the graphics card instead of one per tensor.
  torch::Tensor total;
  for (const torch::Tensor& parameter : parameters) {
    const torch::Tensor gradient = parameter.grad();
    if (!gradient.defined()) {
      continue;
    }
    torch::Tensor values = gradient_values(gradient);
    values.mul_(1.0 / scale_);
    const torch::Tensor part = values.sum().to(torch::kFloat32);
    total = total.defined() ? total + part : part;
  }
  const bool finite = !total.defined() || std::isfinite(total.item<double>());
  if (finite) {
    ++good_steps_in_a_row_;
    if (good_steps_in_a_row_ >= growth_steps_) {
      scale_ *= kScaleChangeFactor;
      good_steps_in_a_row_ = 0;
    }
    return true;
  }
  ++skipped_steps_;
  good_steps_in_a_row_ = 0;
  scale_ /= kScaleChangeFactor;
  if (scale_ < kSmallestScale) {
    throw std::runtime_error("gradients are not finite even without loss scaling");
  }
  return false;
}

}  // namespace localmind
