#pragma once

// A bound on a scalar formula's modulus over a comprehension's scope, as an exact expression in the parameters and the
// consts (a fallback's α is a symbolic bound, so pricing never visits the stored values): from range analysis for an
// index formula cast to a value, narrowed by the brackets of the products around it (Bounder.h); a value fixed at each
// target size by its modulus there; and by the formula's structure for the rest (|a + b| ≤ |a| + |b|,
// |a·b| = |a|·|b|, a bracket ≤ 1, |phase| = 1, |exp(s)| = exp(Re s): exp of the upper end of s's range where s is
// real (Bounder::range, which keeps the sign: exp(−(i − j)²/16) ≤ 1), 1 where s is imaginary by its form, else
// exp(|s|), |√s| = √|s|, |s / d| = |s| / |d| for d fixed at each size and ≤ |s| for a varying integer d, Σ over a shape
// ≤ its size times its body's, Π ≤ the body's to the size, |s^k| by the ends of k's range, |log s| of an index s
// ≤ ln max(1, |s|) (+ π where s may be negative), a table's largest entry). nullopt where none is known (a log of a
// value that may be near 0, a quotient by one, a negative power of one, an unknown range).

#include <optional>

#include "Construct/Construction.h"

namespace marble::construct {

mlir::FailureOr<std::optional<math::XId>> magnitudeBound(MatchContext &cx, const normalize::Term &comp,
                                                         const normalize::Env &env, math::ExprId e);

// Whether a scalar formula may take a value off the real line, by its form: false where every part is real (index
// casts, literals, consts, scalar tables of real literals, +, −, ·, brackets, exp of a real, √ of an index decided at
// least 0), so that a fallback loading it needs no phases.
mlir::FailureOr<bool> mayBeComplex(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                   math::ExprId e);

// Whether e is a closed real value: it reads no axis, no variable of a binder around it, and may not be complex.
mlir::FailureOr<bool> closedReal(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                 math::ExprId e);

} // namespace marble::construct
