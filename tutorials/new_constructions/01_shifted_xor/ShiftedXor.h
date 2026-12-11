#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

// Bit k is XORed with the still unchanged bit k + shift. The transpose runs those CNOTs in reverse.
struct ShiftedXor : Construction<{.family = "shifted xor", .name = "shifted xor"}> {
  Matched<Index> shift{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == (column ^ (column >> shift)))); }
  struct Prepared {
    Index distance;
  };

  [[nodiscard]] Accepted<Prepared> when() const {
    return accept_if(row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size()) &&
                         shift >= 1,
                     Prepared{.distance = shift});
  }
  [[nodiscard]] RealizationDescription realization(const Prepared &prepared) const {
    return {.before = "y ⊕ (y >> ", .value = prepared.distance, .after = ")"};
  }
  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    return repeat(Range(data.width() - prepared.distance),
                  [&](Index bit) { return controlled_by(data[bit + prepared.distance], x(data[bit])); });
  }
};

} // namespace marble::declaration
