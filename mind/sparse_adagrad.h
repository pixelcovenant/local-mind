#pragma once

#include <string>
#include <vector>

#include <torch/torch.h>

namespace localmind {

// Trains the page memory. Only the rows (slots) that were read have a
// gradient, and only those rows change. Each row keeps a single running sum
// of its squared gradients (row-wise Adagrad), so the optimizer state is one
// number per slot instead of two copies of the whole memory.
class SparseRowAdagrad {
 public:
  SparseRowAdagrad(std::vector<torch::Tensor> tables, double learning_rate);

  // Applies each table's sparse gradient, then clears it.
  void step();
  void clear_gradients();

  std::vector<torch::Tensor>& squared_gradient_sums() { return squared_gradient_sums_; }

 private:
  std::vector<torch::Tensor> tables_;
  std::vector<torch::Tensor> squared_gradient_sums_;
  double learning_rate_ = 0.0;
};

}  // namespace localmind
