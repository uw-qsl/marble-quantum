#pragma once

#include "marble/math/FactorMultiplicities.h"

// A product as powers of its distinct factors (FormulaPowers.cpp), from which as_powers (Canonical.h,
// FormulaSimplest.cpp) writes a scale's factor. Not installed.

#include <expected>
#include <optional>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"

namespace marble::math::detail {

// A product's factors: one coefficient, the literals folded, and the other factors with their multiplicities, in the
// order first met.
struct Powers {
  Rational coefficient{1};
  std::vector<std::pair<ExprId, Integer>> factors;
};

// A literal's value: an integer or decimal literal, or a quotient of two (s/0 = 0); nullopt for any other formula.
std::optional<Rational> literal(const Formulas &formulas, ExprId e);

// Whether e is a product that passes factors on: a product, a negation, or a power to a positive integer literal.
bool is_product(const Formulas &formulas, ExprId e);

// e's factors with their multiplicities, each node of e's graph read once: its products, negations (−1 and the
// operand) and powers to a positive integer literal (k factors of the base) passed on, the literals folded where their
// powers take no more bits as values than as c ^ m (0 and ±1 always).
std::expected<Powers, Error> powers_of(Formulas &formulas, ExprId e, const Budget &budget);

// The product the powers write, `scalar` its sort: the coefficient first, a decimal where it alone makes the product
// scalar (2.0 * N, and 1.0 * N for 0.5 * 2 * N), then f ^ m for m > 1.
std::expected<ExprId, Error> product_of(Formulas &formulas, const Powers &powers, bool scalar, const Budget &budget);

// The product view may expose unary negation as the extra factor -1.
std::expected<std::vector<WrittenFactor>, Error> signed_written_factors(const Context &ctx, const Formulas &formulas,
                                                                        ExprId e, std::optional<ExprId> minusOne);

} // namespace marble::math::detail
