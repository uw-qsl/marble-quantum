#pragma once

// Read coefficients as rational constants. Write rationals as formulas.

#include <optional>

#include "Normalize/Build.h"
#include "marble/math/Context.h"

namespace marble::saturate {

// e as a rational constant: a literal, and sums, differences, negations, products and quotients of them; nullopt
// otherwise (a parameter, a const, an index, an irrational).
std::optional<math::Rational> rationalConstant(const math::Formulas &formulas, math::ExprId e);

// r as a formula, p/q of integer literals (a `rational` literal is a finite decimal), −(p/q) for a negative one;
// failure() after a diagnostic.
mlir::FailureOr<math::ExprId> rationalFormula(normalize::Build &b, const math::Rational &r);

} // namespace marble::saturate
