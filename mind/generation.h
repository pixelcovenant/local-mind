#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <string>

#include "mind/chat_engine.h"
#include "mind/pmm_model.h"

namespace localmind {

struct GenerationSettings {
  std::int64_t max_bytes = 0;
  double temperature = 1.0;
  // Generation stops after writing this byte, if set (kTurnEnd in chat).
  std::optional<std::uint8_t> stop_byte;
};

// Continues prompt one byte at a time. Only the last context_bytes bytes are
// used. Returns the new bytes only (including the stop byte if reached).
std::string generate_bytes(PmmModel& model, const std::string& prompt, const GenerationSettings& settings,
                           std::mt19937_64& generator, const torch::Device& device);

// Chat's fast path: feeds `input` into the engine, then writes up to
// max_bytes more, one byte at a time; each byte costs one step no matter
// how long the conversation is. Every written byte is fed back in, so the
// engine is ready for the next input. Returns the written bytes only.
std::string continue_chat(ChatEngine& engine, const std::string& input, const GenerationSettings& settings,
                          std::mt19937_64& generator);

// Shows control bytes as readable markers, for logs and the terminal.
std::string make_printable(const std::string& bytes);

}  // namespace localmind
