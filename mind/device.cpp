#include "mind/device.h"

#include <ATen/Context.h>

#include <stdexcept>

namespace localmind {

torch::Device prepare_device(const std::string& wanted) {
  at::globalContext().setUserEnabledCuDNN(false);
  at::globalContext().setSDPUseCuDNN(false);
  if (wanted == "cpu") {
    return torch::Device(torch::kCPU);
  }
  if (wanted != "cuda") {
    throw std::invalid_argument("device must be cuda or cpu, got " + wanted);
  }
  if (!torch::cuda::is_available()) {
    throw std::runtime_error("the cuda device was asked for, but no CUDA device is available");
  }
  return torch::Device(torch::kCUDA, 0);
}

}  // namespace localmind
