#pragma once

#include <vector>

#include "Construct/ChildCircuit.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

using ChildOffers = construct::LoaderOffers;
using construct::ChildCircuit;

struct RegisterWidths {
  math::XId rows;
  math::XId columns;
  friend bool operator==(const RegisterWidths &, const RegisterWidths &) = default;
};

// The shapes of an entry's rows and columns, the widths of their registers and how many values each holds.
struct EntryDimensions {
  RegisterShape rows;
  RegisterShape columns;
  RegisterWidths widths;
  ExactNumber rowCount;
  ExactNumber columnCount;
};

[[nodiscard]] std::optional<math::XId> entry_width(const EntryRegisters &registers, EntrySide side);
[[nodiscard]] std::optional<EntryDimensions> entry_dimensions(const EntryRegisters &registers);
// The entries f(x, y) as the diagonal f(p)·[p = q] on the rows' and the columns' registers joined, rows first.
[[nodiscard]] std::optional<normalize::Term> diagonal_of_entries(const EntryRegisters &registers);
// The circuits selection offers for a child matrix, best first.
[[nodiscard]] std::vector<ChildCircuit> child_candidates(const EntryRegisters &registers, const normalize::Term &child,
                                                         ChildOffers offers);
// A child circuit's subnormalization as an exact number.
[[nodiscard]] ExactNumber subnormalization_of(const ChildCircuit &child);

// Any entries read as a diagonal on the rows' and the columns' registers joined, in the nouns a header writes with: the
// square root of the number of entries, and the diagonal f(p)·[p = q] as a found matrix.
struct EntriesAsDiagonal {
  Formula scale;
  Matrix diagonal;
};
// The entries as that diagonal, none where the loader offers no circuit for it.
[[nodiscard]] std::optional<EntriesAsDiagonal> entries_as_diagonal(const EntryRegisters &registers);

} // namespace marble::declaration
