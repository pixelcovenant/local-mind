#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace localmind::contest {

// Probabilities of the next byte, one per byte value.
using ByteProbabilities = std::array<double, 256>;

// Settings every design receives from the bench.
struct DesignSettings {
  // A folder the design may use for pages on the SSD; it is emptied before each run.
  std::string work_folder;
  // Hard RAM limit for the whole process, pages cached in RAM included.
  std::size_t ram_limit_bytes = 0;
  std::uint64_t seed = 0;
};

// One competing design. The bench drives it byte by byte:
//   predict() -> the bench scores the true byte -> advance(true byte, learning)
// Rules every design follows (docs/CONTEST.md):
// - one thread; no graphics card; no backpropagation through a network;
// - stays within settings.ram_limit_bytes;
// - predict() returns strictly positive probabilities that add up to 1.
class Predictor {
 public:
  virtual ~Predictor() = default;
  virtual void predict(ByteProbabilities& probabilities) = 0;
  // Moves on by one byte. With learning on the design may update itself
  // from the byte it just tried to predict; with learning off it must not.
  virtual void advance(std::uint8_t actual_byte, bool learning) = 0;
  // Bytes of learned state (RAM plus SSD), for the size report.
  virtual std::size_t learned_bytes() const = 0;
};

using DesignFactory = std::function<std::unique_ptr<Predictor>(const DesignSettings&)>;

std::map<std::string, DesignFactory>& registered_designs();

struct DesignRegistration {
  DesignRegistration(const std::string& name, DesignFactory factory) {
    registered_designs()[name] = std::move(factory);
  }
};

}  // namespace localmind::contest

// Registers a design under a name, from its own .cpp file:
//   LM_REGISTER_DESIGN(page_walker, [](const DesignSettings& s) { return std::make_unique<PageWalker>(s); });
#define LM_REGISTER_DESIGN(design_name, factory) \
  static const localmind::contest::DesignRegistration design_registration_##design_name{#design_name, factory}
