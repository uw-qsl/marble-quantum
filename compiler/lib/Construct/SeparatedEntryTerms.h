#pragma once

#include <vector>

#include "Construct/RegisterConstructionTerms.h"
#include "Construct/StatePreparationTerms.h"

namespace marble::declaration {

using construct::FixedVectorTable;
using construct::StatePreparation;

// The factors of an entry that read only the row, only the column, and neither.
struct SeparatedEntryFactors {
  std::vector<math::ExprId> rows;
  std::vector<math::ExprId> columns;
  std::vector<math::ExprId> closed;
};

// Each side's table of fixed amplitudes, or none for a side without factors, whose state is uniform.
struct StateTables {
  std::optional<FixedVectorTable> rows;
  std::optional<FixedVectorTable> columns;
};

[[nodiscard]] std::optional<SeparatedEntryFactors> separate_entry_factors(const EntryRegisters &registers);
// The tables of both sides, where each fits a register of fixed size and reading both fits the work budget.
[[nodiscard]] std::optional<StateTables> state_tables(const EntryRegisters &registers,
                                                      const SeparatedEntryFactors &factors);
// One side's state: uniform without a table, else its real amplitudes by register code with their norm.
[[nodiscard]] std::optional<StatePreparation> read_state(const EntryRegisters &registers, EntrySide side,
                                                         const std::optional<FixedVectorTable> &table);
// The state with the rotation angles that prepare its table, found once for equal tables. A uniform state needs none.
[[nodiscard]] std::optional<StatePreparation> with_rotation_angles(const EntryRegisters &registers,
                                                                   StatePreparation state);
// A state's amplitudes by register code, or none for a uniform state.
[[nodiscard]] std::vector<Formula> listed_amplitudes(const EntryRegisters &registers, const StatePreparation &state);
// The state's norm.
[[nodiscard]] ExactNumber norm_of(const StatePreparation &state);

// A coefficient times a row state and a column state, c |u><v|, in the nouns a header writes with: the coefficient,
// each side's listed amplitudes by register code (none where the side's state is uniform) and each side's norm.
struct RankOneStates {
  Formula coefficient;
  std::vector<Formula> rows;
  std::vector<Formula> columns;
  Formula row_norm;
  Formula column_norm;
};
// None where the entries do not separate into a row and a column factor, a side's table does not fit the register or
// the work budget, or a state's rotation angles are not found.
[[nodiscard]] std::optional<RankOneStates> rank_one_states(const EntryRegisters &registers);

} // namespace marble::declaration
