#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

// A reflection about the uniform vector, scaled by the difference between diagonal and off-diagonal entries.
struct Reflection : Construction<{.family = "reflection", .name = "uniform"}> {
  Matched<Formula> entry;
  const Formula diagonal = bracket(row == column);

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  struct Prepared {
    Formula coefficient;
  };

  [[nodiscard]] Accepted<Prepared> when() const {
    const Formula offDiagonal = substitute(entry, diagonal, bracket(Condition(false)));
    const Formula onDiagonal = substitute(entry, diagonal, bracket(Condition(true)));
    const Formula coefficient = onDiagonal - offDiagonal;
    return accept_if(row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size()) &&
                         row.range().size() > 1 && does_not_read(offDiagonal, any_index) &&
                         does_not_read(onDiagonal, any_index) && coefficient != 0 &&
                         offDiagonal * row.range().size() == -2 * coefficient,
                     Prepared{.coefficient = coefficient});
  }
  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    const Index highest = data.width() - 1;
    return sequence(h(data), x(data), controlled_by(data.lowest(highest), z(data[highest])), x(data), h(data),
                    phase(arg(prepared.coefficient)));
  }
};

} // namespace marble::declaration
