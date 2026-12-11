#pragma once

#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// An exact value found from the entry, as the Formula or the Index a Prepared holds.
[[nodiscard]] inline Formula formula_of(const EntryRegisters &registers, math::XId value) {
  return exact_number(registers, value);
}
[[nodiscard]] inline Index count_index(const EntryRegisters &registers, math::XId count) {
  return exact_index(registers, count);
}

} // namespace marble::declaration
