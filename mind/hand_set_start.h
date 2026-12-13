#pragma once

#include <cstdint>

#include "mind/byte_data.h"
#include "mind/pmm_model.h"

namespace localmind {

struct HandSetStartReport {
  std::int64_t bytes_counted = 0;
  // Bits per byte of the counted three-byte predictions on the bytes that
  // were counted: the best the counted pages alone can do on that text.
  double counted_bits_per_byte = 0.0;
};

// The hand-set start, part 2 (outline PART 2, THE HAND-SET START): one pass
// over English text counts which byte follows each one-, two- and
// three-byte context, and the counts are written straight into the context
// memory's pages as log-probabilities. The context projection and the byte
// head are set to matching fixed patterns (rows of a Hadamard matrix, which
// are exactly representable with 1.58-bit weights), so from step 0 the
// model predicts English bytes as well as the counts do. Everything else
// keeps its random start, and training adjusts all of it.
//
// smoothing blends each context's counts with the shorter context's
// prediction, so contexts seen only a few times are not over-trusted.
HandSetStartReport apply_hand_set_start(PmmModel& model, const ByteFile& english, std::int64_t bytes_to_count,
                                        double smoothing);

}  // namespace localmind
