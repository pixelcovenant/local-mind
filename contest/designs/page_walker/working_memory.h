#pragma once

// Working memory: a small set of short-lived pages taught by every byte read,
// learning or not. A working page holds only what happened within the last
// kWorkingWindowBytes bytes, like the context window of a network: once
// older than the window it is treated as empty. It lets the walker follow
// the text in front of it (a name just used, a repeated phrase) without
// changing what it has learned.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "contest/designs/page_walker/page_store.h"
#include "contest/designs/page_walker/tuning.h"

namespace localmind::contest::page_walker {

class WorkingMemory {
 public:
  WorkingMemory() : pages_(kWorkingPages), created_at_(kWorkingPages, 0) {}

  const Page* find(std::uint64_t address, std::uint64_t now) const {
    const std::size_t slot = slot_of(address);
    if (!is_live(slot, address, now)) {
      return nullptr;
    }
    return &pages_[slot];
  }

  void teach(std::uint64_t address, std::uint8_t actual_byte, std::uint64_t now) {
    const std::size_t slot = slot_of(address);
    if (!is_live(slot, address, now)) {
      pages_[slot] = Page{};
      pages_[slot].check = check_of(address);
      created_at_[slot] = now;
    }
    strengthen_vote(pages_[slot], actual_byte);
  }

 private:
  static constexpr std::size_t kWorkingPages = std::size_t{1} << 16;

  bool is_live(std::size_t slot, std::uint64_t address, std::uint64_t now) const {
    return pages_[slot].check == check_of(address) && now - created_at_[slot] < kWorkingWindowBytes;
  }

  static std::size_t slot_of(std::uint64_t address) { return static_cast<std::size_t>(address & (kWorkingPages - 1)); }

  static std::uint32_t check_of(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 32) | 1U; }

  std::vector<Page> pages_;
  // Byte position at which each page was created; all its votes are newer.
  std::vector<std::uint64_t> created_at_;
};

}  // namespace localmind::contest::page_walker
