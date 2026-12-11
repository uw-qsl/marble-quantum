#pragma once

// The atom table: everything the decider knows about each kind of non-polynomial atom, kept in one place and read by
// step 5b (AtomBounds.cpp) as each bounded atom's ends. A new kind of fact is a new entry here, not a new step.
// Internal to math/lib.

#include <cstdint>
#include <expected>
#include <optional>

#include "Metered.h"
#include "marble/math/Formula.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

// An atom's least value or its greatest.
enum class End : std::uint8_t { low, high };

// m times an atom's end, for a kind bounded only so (div: a - m + 1 <= m t <= a, with m >= 1).
struct Scaled {
  PolyId m;
  PolyId end;
};

// What the table gives on one side of an atom: an end, a polynomial the atom lies on that side of; where the end is
// no polynomial (a div whose quotient is none), the end scaled; and a weak end (div and mod), weaker than the others
// where they hold, which a second proof takes once a proof without it has failed. Each nullopt where its side condition
// (a divisor at least 1, an operand at least 0) is not proved.
struct Ends {
  std::optional<PolyId> exact;
  std::optional<Scaled> scaled;
  std::optional<PolyId> weak;
  bool offers_weak = false; // the kind has weak ends, asked for or not
};

// A step of the table, or of step 5b that reads it (AtomBounds.h): a frame on the one explicit stack
// (TraversalFrame.h), so that proofs nested as deep as atoms nest take no native stack.
template <class Value> using Step = Traversal<std::expected<Value, Error>>;

// Proves p >= 0 as the step that asks can: by steps 1 to 5, and through p's own atoms, each polynomial once for the
// decision (AtomBounds.cpp). It makes the proof's step, which the entry that asks awaits.
using Prove = FunctionRef<Step<bool>(PolyId)>;

// What an entry asks with and builds in.
struct Asking {
  Context &ctx;
  const Scope &scope;
  Prove prove;
  Meter &meter;
};

// Whether the table bounds t: div, mod, parity, an index lookup, pow, the shifts, and and xor (the definitions give
// each its ends), isum and iprod, and a variable (0, and a free one's extent less 1 in the scope).
bool bounded(const Context &ctx, SymbolId t);

// t's ends on the side `end`, its weak end only when `weak` asks for it. t is bounded.
Step<Ends> ends(const Asking &asking, SymbolId t, End end, bool weak);

} // namespace marble::math::detail
