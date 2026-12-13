#include "mind/sparse_adagrad.h"

#include <stdexcept>

namespace localmind {

namespace {

constexpr double kAdagradEpsilon = 1e-8;

}  // namespace

SparseRowAdagrad::SparseRowAdagrad(std::vector<torch::Tensor> tables, double learning_rate)
    : tables_(std::move(tables)), learning_rate_(learning_rate) {
  for (const torch::Tensor& table : tables_) {
    if (table.dim() != 2) {
      throw std::invalid_argument("SparseRowAdagrad: tables must be two-dimensional");
    }
    squared_gradient_sums_.push_back(torch::zeros({table.size(0)}, table.options().requires_grad(false)));
  }
}

void SparseRowAdagrad::step() {
  torch::NoGradGuard no_gradient;
  for (std::size_t index = 0; index < tables_.size(); ++index) {
    torch::Tensor& table = tables_[index];
    const torch::Tensor gradient = table.grad();
    if (!gradient.defined()) {
      continue;
    }
    if (!gradient.is_sparse()) {
      throw std::runtime_error("SparseRowAdagrad: expected a sparse gradient for the page memory");
    }
    // Coalescing adds up repeated rows, so each slot is updated once.
    const torch::Tensor coalesced = gradient.coalesce();
    const torch::Tensor rows = coalesced.indices()[0];
    const torch::Tensor row_gradients = coalesced.values();

    torch::Tensor& sums = squared_gradient_sums_[index];
    sums.index_add_(0, rows, row_gradients.pow(2).mean(1));
    const torch::Tensor row_scale = sums.index_select(0, rows).sqrt().add_(kAdagradEpsilon).unsqueeze(1);
    table.index_add_(0, rows, row_gradients / row_scale * -learning_rate_);
  }
  clear_gradients();
}

void SparseRowAdagrad::clear_gradients() {
  for (torch::Tensor& table : tables_) {
    table.mutable_grad() = torch::Tensor();
  }
}

}  // namespace localmind
