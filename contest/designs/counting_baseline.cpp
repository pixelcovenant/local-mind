// Reference design: counts which byte followed each pair of bytes, and
// predicts from those counts. The simplest learner there is; every real
// design should beat it.

#include <memory>
#include <vector>

#include "contest/predictor.h"

namespace localmind::contest {
namespace {

constexpr std::size_t kContexts = 256 * 256;
// Added to every count, so an unseen byte keeps a small probability.
constexpr double kPriorCount = 0.05;

class CountingBaseline : public Predictor {
 public:
  CountingBaseline() : counts_(kContexts * 256, 0), totals_(kContexts, 0) {}

  void predict(ByteProbabilities& probabilities) override {
    const std::size_t context = current_context();
    const double total = static_cast<double>(totals_[context]) + kPriorCount * 256.0;
    for (std::size_t byte = 0; byte < 256; ++byte) {
      probabilities[byte] = (static_cast<double>(counts_[context * 256 + byte]) + kPriorCount) / total;
    }
  }

  void advance(std::uint8_t actual_byte, bool learning) override {
    if (learning) {
      const std::size_t context = current_context();
      ++counts_[context * 256 + actual_byte];
      ++totals_[context];
    }
    previous_ = last_;
    last_ = actual_byte;
  }

  std::size_t learned_bytes() const override {
    return counts_.size() * sizeof(std::uint32_t) + totals_.size() * sizeof(std::uint32_t);
  }

 private:
  std::size_t current_context() const { return static_cast<std::size_t>(previous_) * 256 + last_; }

  std::vector<std::uint32_t> counts_;
  std::vector<std::uint32_t> totals_;
  std::uint8_t previous_ = 0;
  std::uint8_t last_ = 0;
};

}  // namespace

LM_REGISTER_DESIGN(counting_baseline,
                   [](const DesignSettings&) -> std::unique_ptr<Predictor> { return std::make_unique<CountingBaseline>(); });

}  // namespace localmind::contest
