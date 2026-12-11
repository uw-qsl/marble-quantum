#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

struct WalshHadamard : Construction<{.family = "Walsh–Hadamard", .name = "H"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(power(-1, parity(row & column))); }
  [[nodiscard]] Condition when() const { return is_power_of_two(row.range().size()) && row.range() == column.range(); }
  [[nodiscard]] Formula subnormalization() const { return power(row.range().size(), Formula(1) / 2); }
  [[nodiscard]] Circuit circuit() const { return h(column.qubits()); }
};

} // namespace marble::declaration
