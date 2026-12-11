#pragma once

// Bounds read from comparisons such as x < b, b ≤ x, and x = b, with b closed.

#include "Construct/Construction.h"

namespace marble::construct {

// A bracket x ⋈ b or b ⋈ x (⋈ one of <, ≤, >, ≥, =), under `not` and 1 − [·] (the unfolded forms of ≤, ≥ and >), b
// closed and of index sort, x one component of comp's row or column read through the canonical form of their
// difference (±x + c): read as x < τ, x ≥ τ or x = τ, τ a polynomial in the parameters. none for any other factor (and
// for x ≠ b, whose support can be disjoint).
struct Bracket {
  enum class Kind : std::uint8_t { below, atLeast, equal };
  math::Axis axis; // x: its variable, and its component's path where its shape has several
  Kind kind = Kind::below;
  math::PolyId tau;
};
mlir::FailureOr<std::optional<Bracket>> bracketOf(MatchContext &cx, const normalize::Term &comp,
                                                  const normalize::Env &env, math::ExprId e);

// The same comparison from its canonical difference lhs − rhs, on the named integer axis.
// The comparison is <, ≤, >, ≥, or unnegated equality. For example, 1 − p at equality restricts p to 1.
mlir::FailureOr<std::optional<Bracket>> bracketOnAxis(normalize::Queries &queries, const math::Axis &axis,
                                                      math::PolyId difference, math::FormulaOp comparison);

// The bounds the brackets give: [lo, hi) contributions, as expressions.
struct Bounds {
  std::vector<math::XId> lows;
  std::vector<math::XId> highs;
};

// A bracket (bracketOf) on the row or the column of `comp` itself (one variable on one axis): its bound added to
// `bounds`. false for any other factor.
mlir::FailureOr<bool> intervalBracket(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                      math::ExprId e, Bounds &bounds);

// The interval [lo, hi) of Range m the bounds leave: lo = max(0, the lower bounds), hi = min(m, the upper bounds).
struct Interval {
  math::XId lo;
  math::XId hi;
};
Interval intervalOf(math::ExactExprs &x, Bounds bounds, math::XId m);

// One comparison of a component with a threshold: [x_d ≥ threshold] (`above`) or its negation, the threshold strictly
// inside the component's values at every size of the domain (1 ≤ t ≤ m − 1 decided): the comparator's range.
struct Literal {
  std::size_t component = 0; // of comp's row, the first 0
  math::XId threshold;
  bool above = true;
};
// A bracket (bracketOf) on one component of comp's row as the conjunction of its literals: x_d = τ is two, [x_d ≥ τ]
// and ¬[x_d ≥ τ + 1]. A literal decided constant at every size of the domain is left out where it is true, and makes
// the bracket `never` (false everywhere) where it is false; no literals: true everywhere. none where e is no such
// bracket, or a literal is decided neither way and outside the comparator's range.
struct Conjunction {
  std::vector<Literal> literals;
  bool never = false;
};
mlir::FailureOr<std::optional<Conjunction>> literalsOf(MatchContext &cx, const normalize::Term &comp,
                                                       const normalize::Env &env, math::ExprId e);

} // namespace marble::construct
