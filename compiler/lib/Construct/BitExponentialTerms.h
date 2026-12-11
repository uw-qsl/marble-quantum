#pragma once

// The family reader of a bit exponential: a closed coefficient times base^(step * row) on a single-coordinate diagonal.

#include "Construct/DiagonalEntry.h"

namespace marble::declaration {

// The coefficient's scale, the base, the step, and the product over the bits of max(1, |weight of the bit|).
struct BitExponentialTerms {
  Formula scale;
  Formula base;
  Formula step;
  Formula norm;
};
// None where the diagonal is not base^(step * row) with real weights on both branches of each bit.
[[nodiscard]] std::optional<BitExponentialTerms> bit_exponential_terms(const EntryRegisters &registers);

} // namespace marble::declaration
