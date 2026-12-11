#pragma once

// The constraints of a program's domain: Range m needs m >= 1, and c^m needs m >= 0. The box of the parameters'
// minima contains the domain; a constraint the minima do not imply is an irregular one (Range (n − m): n − m >= 1;
// Range (2^(n − m) + 1): n − m >= 0), and every target, witness and existential verdict must respect it, because the
// box holds points outside the domain (a witness at n = m, a Σ over Range (−1), an unboundedness read off the box).
// The front end writes the constraints in the domain attribute as the source wrote them, because the core's canonical
// sizes can lose one (2 · 2^(n − m) is 2^(n − m + 1), whose exponent's constraint is weaker); for a program written in
// the dialect they are read again from the sizes.

#include <cstdint>
#include <expected>
#include <vector>

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"

namespace marble {

// expr >= bound, expr a formula in the parameters.
struct DomainConstraint {
  enum class Kind : std::uint8_t {
    declared, // the domain attribute's
    size,     // a size the program writes, at least 1
    exponent, // the exponent of a power inside a size, at least 0
  };
  math::ExprId expr;
  math::Integer bound;
  Kind kind = Kind::declared;
};

// The constraints in the program's given attribute. Every parameter in them belongs to the declared domain.
mlir::FailureOr<math::Domain> givenConstraints(ProgramOp program, const math::Domain &domain);

// Every constraint of the program's domain, each once in the order first met: the domain attribute's, then every size
// the program writes (its terms' and binders' shapes, its tables', and the extents of the binders inside its formulas:
// a Σ or Π in a comprehension's body, a scale factor, a table entry) at least 1, and the exponent of every power
// inside such a size at least 0. failure() after a diagnostic at the program (a domain that does not read).
mlir::FailureOr<std::vector<DomainConstraint>> domainConstraints(ProgramOp program);

// A constraint's room in `ctx`: expr − bound, at least 0 on the domain.
std::expected<math::PolyId, math::Error> roomOf(math::Context &ctx, math::Formulas &formulas,
                                                const DomainConstraint &c);
// Whether the box of `ctx`'s minima proves a room at least 0 (undecided, or past a budget: not proved).
bool provedOnTheBox(math::Context &ctx, math::PolyId room);

} // namespace marble
