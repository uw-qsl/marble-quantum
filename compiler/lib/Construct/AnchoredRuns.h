#pragma once

// The words route's pieces and runs (AnchoredWords.cpp says which factors make one pass): the pieces of a word with no
// earlier-qubit sign cut into passes of unary iteration, each reading the registers as they are or shifted to its
// digits.

#include <set>
#include <vector>

#include "Construct/AnchoredGates.h"
#include "Construct/AnchoredPlan.h"

namespace marble::construct {

using IndexSet = std::set<std::size_t>;

// The indices an anchor's digits read, in the digits' order (the first highest), once each.
inline std::vector<std::size_t> digitSlots(const Anchor &a) {
  std::vector<std::size_t> out;
  for (const AnchorDigit &d : a.digits) {
    if (!std::ranges::contains(out, d.slot)) {
      out.push_back(d.slot);
    }
  }
  return out;
}

// The indices the anchor's qubit depends on: its digits' and the tables' their shifts read.
inline IndexSet readSlots(const Anchor &a) {
  IndexSet out;
  for (const AnchorDigit &d : a.digits) {
    out.insert(d.slot);
    if (d.shift.kind == ShiftKind::table) {
      out.insert(d.shift.by);
    }
  }
  return out;
}

// The passes of the pieces [from, to), none with an earlier-qubit sign, appended to `steps`; `visited`, where given,
// counts the pieces the run search looks at (a test's measure of its work).
void passes(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to, std::vector<StepPlan> &steps,
            std::size_t *visited = nullptr);

} // namespace marble::construct
