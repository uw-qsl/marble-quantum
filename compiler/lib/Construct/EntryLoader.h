#pragma once

#include "Construct/EntryLoadTerms.h"

namespace marble::declaration {

// Any entries f(x, y): load them as a diagonal on the rows' and the columns' registers joined, between the uniform
// state of the rows and the projection of the columns onto their uniform state.
struct EntryLoader : Construction<{.family = "entry loader", .name = ""}> {
  struct Prepared {
    // The square root of the number of entries, by which the uniform states scale the diagonal's subnormalization.
    Formula scale;
    // The entries f(x, y) as the diagonal f(p)·[p = q] on the columns' and the rows' registers joined.
    Matrix diagonal;
  };

  [[nodiscard]] EntryPattern lhs() const { return all_entries(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto loaded = entries_as_diagonal(registers);
    if (!loaded)
      return {};
    return Prepared{.scale = loaded->scale, .diagonal = loaded->diagonal};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return prepared.scale * subnormalization_of(prepared.diagonal);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return with_fresh_qubits(row.qubits().width(), [&](Qubits fresh) {
      return sequence({prepare_state(uniform(row.range()), fresh),
                       uncontrolled(circuit_of(prepared.diagonal, joined({column.qubits(), fresh}))),
                       inverse(prepare_state(uniform(column.range()), column.qubits())), swap(fresh, row.qubits()),
                       postselect_zero(fresh)});
    });
  }
};

} // namespace marble::declaration
