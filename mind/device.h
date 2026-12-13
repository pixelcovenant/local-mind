#pragma once

#include <string>

#include <torch/torch.h>

namespace localmind {

// Returns the device named "cuda" or "cpu", and turns cuDNN off.
// LibTorch's download bundles only cuDNN's front library, not the parts it
// loads on demand, so any cuDNN call aborts the program. The PMM needs none:
// it has no convolutions, and attention uses LibTorch's own GPU kernels.
torch::Device prepare_device(const std::string& wanted);

}  // namespace localmind
