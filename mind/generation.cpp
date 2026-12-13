#include "mind/generation.h"

#include <stdexcept>
#include <vector>

#include "mind/byte_data.h"

namespace localmind {

namespace {

std::uint8_t sample_byte(const torch::Tensor& last_logits, double temperature, std::mt19937_64& generator) {
  if (temperature <= 0.0) {
    throw std::invalid_argument("generation temperature must be positive");
  }
  const torch::Tensor probabilities = torch::softmax(last_logits.to(torch::kCPU).to(torch::kFloat64) / temperature, -1);
  const auto values = probabilities.accessor<double, 1>();
  // Sampling with our own generator keeps generation reproducible from a seed.
  std::uniform_real_distribution<double> pick(0.0, 1.0);
  double remaining = pick(generator);
  for (std::int64_t byte = 0; byte < kByteValues; ++byte) {
    remaining -= values[byte];
    if (remaining <= 0.0) {
      return static_cast<std::uint8_t>(byte);
    }
  }
  return static_cast<std::uint8_t>(kByteValues - 1);
}

}  // namespace

std::string generate_bytes(PmmModel& model, const std::string& prompt, const GenerationSettings& settings,
                           std::mt19937_64& generator, const torch::Device& device) {
  torch::NoGradGuard no_gradient;
  const std::int64_t context_bytes = model->settings().context_bytes;
  std::vector<std::int64_t> context(prompt.begin(), prompt.end());
  for (auto& value : context) {
    value = static_cast<std::uint8_t>(value);
  }
  std::string written;
  for (std::int64_t count = 0; count < settings.max_bytes; ++count) {
    const auto window_start = context.size() > static_cast<std::size_t>(context_bytes)
                                  ? context.end() - context_bytes
                                  : context.begin();
    std::vector<std::int64_t> window(window_start, context.end());
    if (window.empty()) {
      window.push_back(kDocumentSeparator);
    }
    const torch::Tensor inputs =
        torch::tensor(window, torch::kInt64).unsqueeze(0).to(device);
    const torch::Tensor logits = model->forward(inputs);
    const std::uint8_t next = sample_byte(logits[0][-1], settings.temperature, generator);
    written.push_back(static_cast<char>(next));
    context.push_back(next);
    if (settings.stop_byte.has_value() && next == settings.stop_byte.value()) {
      break;
    }
  }
  return written;
}

std::string continue_chat(ChatEngine& engine, const std::string& input, const GenerationSettings& settings,
                          std::mt19937_64& generator) {
  if (input.empty()) {
    throw std::invalid_argument("continue_chat needs at least one input byte");
  }
  std::vector<float> scores;
  for (const char character : input) {
    scores = engine.step(static_cast<std::uint8_t>(character));
  }
  std::string written;
  for (std::int64_t count = 0; count < settings.max_bytes; ++count) {
    const torch::Tensor last_scores = torch::from_blob(scores.data(), {kByteValues}, torch::kFloat32);
    const std::uint8_t next = sample_byte(last_scores, settings.temperature, generator);
    written.push_back(static_cast<char>(next));
    scores = engine.step(next);
    if (settings.stop_byte.has_value() && next == settings.stop_byte.value()) {
      break;
    }
  }
  return written;
}

std::string make_printable(const std::string& bytes) {
  std::string printable;
  for (const char character : bytes) {
    const auto byte = static_cast<std::uint8_t>(character);
    if (byte == kUserTurn) {
      printable += "[USER] ";
    } else if (byte == kAssistantTurn) {
      printable += "[PMM] ";
    } else if (byte == kTurnEnd) {
      printable += " [END]\n";
    } else if (byte == kDocumentSeparator) {
      printable += "\n[DOCUMENT END]\n";
    } else {
      printable.push_back(character);
    }
  }
  return printable;
}

}  // namespace localmind
