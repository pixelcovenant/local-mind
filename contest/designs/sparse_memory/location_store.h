#pragma once

// The hard locations ("pages") of the sparse_memory design: each one holds
// counters of which byte followed the contexts that activated it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace localmind::contest::sparse_memory {

// 18 symbols fill one 64-byte cache line with the header; one location is
// then one memory read.
constexpr std::size_t kSymbolsPerLocation = 18;
constexpr std::size_t kLocationsPerBucket = 4;

struct alignas(64) Location {
  // Upper bits of the address; zero marks an unused location.
  std::uint32_t check = 0;
  // Sum of the counts, the location's claim to stay when space is needed.
  std::uint16_t total = 0;
  std::uint8_t symbol_count = 0;
  std::uint8_t unused = 0;
  std::array<std::uint8_t, kSymbolsPerLocation> symbols{};
  std::array<std::uint16_t, kSymbolsPerLocation> counts{};

  // Counts are halved when one reaches the limit, so the location keeps
  // following what it sees now and old evidence fades.
  void observe(std::uint8_t symbol, std::uint16_t count_limit) {
    std::size_t slot = find_or_claim_slot(symbol);
    counts[slot] = static_cast<std::uint16_t>(counts[slot] + 1);
    total = static_cast<std::uint16_t>(std::min<std::uint32_t>(total + 1U, count_limit));
    if (counts[slot] >= count_limit) {
      halve_counts();
    }
  }

 private:
  // A full location gives up its least-seen symbol for the new one.
  std::size_t find_or_claim_slot(std::uint8_t symbol) {
    for (std::size_t slot = 0; slot < symbol_count; ++slot) {
      if (symbols[slot] == symbol) {
        return slot;
      }
    }
    if (symbol_count < kSymbolsPerLocation) {
      const std::size_t slot = symbol_count;
      ++symbol_count;
      symbols[slot] = symbol;
      counts[slot] = 0;
      return slot;
    }
    std::size_t weakest = 0;
    for (std::size_t slot = 1; slot < kSymbolsPerLocation; ++slot) {
      if (counts[slot] < counts[weakest]) {
        weakest = slot;
      }
    }
    symbols[weakest] = symbol;
    counts[weakest] = 0;
    return weakest;
  }

  void halve_counts() {
    std::uint32_t new_total = 0;
    for (std::size_t slot = 0; slot < symbol_count; ++slot) {
      counts[slot] = static_cast<std::uint16_t>((counts[slot] + 1U) / 2U);
      new_total += counts[slot];
    }
    total = static_cast<std::uint16_t>(new_total);
  }
};

static_assert(sizeof(Location) == 64, "a location must fill exactly one cache line");

// All hashed hard locations of every family, in buckets of a few locations
// so that an address has several places it may live.
class LocationStore {
 public:
  explicit LocationStore(std::size_t memory_bytes)
      : bucket_count_(std::max<std::size_t>(1, memory_bytes / (sizeof(Location) * kLocationsPerBucket))),
        locations_(bucket_count_ * kLocationsPerBucket) {}

  // The location with this address, or nullptr if there is none. Never
  // changes the store, so predicting with learning off leaves it intact.
  const Location* find(std::uint64_t address) const {
    const std::size_t first = bucket_start(address);
    const std::uint32_t wanted = check_of(address);
    for (std::size_t offset = 0; offset < kLocationsPerBucket; ++offset) {
      if (locations_[first + offset].check == wanted) {
        return &locations_[first + offset];
      }
    }
    return nullptr;
  }

  // The location with this address; if there is none, the weakest location
  // of the bucket is cleared and given this address.
  Location& find_or_allocate(std::uint64_t address) {
    const std::size_t first = bucket_start(address);
    const std::uint32_t wanted = check_of(address);
    std::size_t weakest = first;
    for (std::size_t index = first; index < first + kLocationsPerBucket; ++index) {
      if (locations_[index].check == wanted) {
        return locations_[index];
      }
      if (locations_[index].total < locations_[weakest].total) {
        weakest = index;
      }
    }
    locations_[weakest] = Location{};
    locations_[weakest].check = wanted;
    return locations_[weakest];
  }

  std::size_t memory_bytes() const { return locations_.size() * sizeof(Location); }

 private:
  std::size_t bucket_start(std::uint64_t address) const {
    return static_cast<std::size_t>(address % bucket_count_) * kLocationsPerBucket;
  }

  // Never zero, because zero marks an unused location.
  static std::uint32_t check_of(std::uint64_t address) {
    const auto check = static_cast<std::uint32_t>(address >> 32);
    return check == 0 ? 1U : check;
  }

  std::size_t bucket_count_;
  std::vector<Location> locations_;
};

}  // namespace localmind::contest::sparse_memory
