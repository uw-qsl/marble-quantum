#pragma once

// A question asked of the subformulas of a formula, read on an explicit stack: a walk that only visits,
// so it needs no frames, and a formula is read in one loop at any depth of nesting.

#include <cstdint>

#include "marble/math/Formula.h"
#include "marble/math/FunctionRef.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::math {

// What the question answers at one subformula.
enum class AtSubformula : std::uint8_t {
  found,         // yes, here: the walk ends
  notHere,       // no, and nothing below it is read
  readArguments, // not here: its arguments are read in turn
};

// Whether `at` answers found at some subformula of e (e itself included). Each node reached is asked once for each
// parent that reaches it, depth first, a node's arguments left to right (the order a recursive reading would take);
// what waits is at most the subformulas. `at` makes no formula (f is the arena's). Example: whether e reads a table is
// at(f) = found for a lookup, else readArguments.
inline bool anySubformula(const Formulas &formulas, ExprId e, FunctionRef<AtSubformula(const Formula &)> at) {
  llvm::SmallVector<ExprId, 16> waiting{e};
  while (!waiting.empty()) {
    const Formula &f = node(formulas, waiting.pop_back_val());
    switch (at(f)) {
    case AtSubformula::found:
      return true;
    case AtSubformula::notHere:
      break;
    case AtSubformula::readArguments:
      waiting.append(f.args.rbegin(), f.args.rend());
      break;
    }
  }
  return false;
}

} // namespace marble::math
