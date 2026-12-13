#pragma once

#include <cstdint>

namespace localmind::contest::chunk_graph {

// A strong 64-bit mix (the splitmix64 finaliser), so that table slots and
// check values taken from different bits of one hash are independent.
inline std::uint64_t mix_hash(std::uint64_t value) {
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebULL;
  value ^= value >> 31;
  return value;
}

inline std::uint64_t combine_hash(std::uint64_t seed, std::uint64_t value) {
  return mix_hash(seed ^ (value + 0x9e3779b97f4a7c15ULL));
}

}  // namespace localmind::contest::chunk_graph
