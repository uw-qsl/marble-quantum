#pragma once

#include <vector>

#include "Construct/SeparatedEntryTerms.h"

namespace marble::declaration {

// A coefficient times a row state and a column state: c |u><v|.
struct RankOne : Construction<{.family = "rank one", .name = ""}> {
  struct Prepared {
    Formula coefficient;
    // Each side's amplitudes by register code, or none where the side's state is uniform.
    std::vector<Formula> rows;
    std::vector<Formula> columns;
    Formula rowNorm;
    Formula columnNorm;
  };

  [[nodiscard]] EntryPattern lhs() const { return separable_entries(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto states = rank_one_states(registers);
    if (!states)
      return {};
    return Prepared{.coefficient = states->coefficient,
                    .rows = std::move(states->rows),
                    .columns = std::move(states->columns),
                    .rowNorm = states->row_norm,
                    .columnNorm = states->column_norm};
  }

  // The largest singular value of c |u><v| is |c| ‖u‖ ‖v‖.
  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * prepared.rowNorm * prepared.columnNorm;
  }

  // Unprepare the column state on the input, prepare the row state on a fresh register and swap it onto the output.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence({inverse(state(prepared.columns, column.range(), column.qubits())),
                     with_fresh_qubits(row.qubits().width(),
                                       [&](Qubits fresh) {
                                         return sequence(
                                             {state(prepared.rows, row.range(), fresh), swap(fresh, row.qubits())});
                                       }),
                     phase(arg(prepared.coefficient))});
  }

private:
  // A side's state: its listed amplitudes, or uniform on its range where none are listed.
  [[nodiscard]] static ReversibleCircuit state(const std::vector<Formula> &amplitudes, Range range, Qubits q) {
    return amplitudes.empty() ? prepare_state(uniform(range), q) : prepare_state(amplitudes, q);
  }
};

} // namespace marble::declaration
