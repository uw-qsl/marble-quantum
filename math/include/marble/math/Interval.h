#pragma once

// Range analysis: symbolic intervals [lo, hi] with polynomial ends in the parameters, for index formulas, on the
// Context's domain. Whenever a rule does not apply, or a comparison it needs is not decided, the range is unknown
// (nullopt) rather than guessed. The front end's warnings keep their own analysis
// (frontend/marble_quantum/analysis/ranges.py), which this one agrees with or narrows.

#include <cstdint>
#include <expected>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"
#include "marble/math/Sign.h"

namespace marble::math {

// An interval's ends are canonical polynomials, and each carries the formula it was computed from. A formula is kept
// as written and canonical forms are computed from it when they are needed, never stored as its expansion, so the end
// of (n - 1)^200 * i stays a power.
//   Soundness: an end's form is the formula its polynomial was computed from, by the same operations (a sum of the
//   operands' forms for a sum of their polynomials, a product for a product, a k-th power for pow_within, the chosen
//   corner's form for the corner a minimum or maximum chose), so the two are one value on the domain. A form is
//   absent where the end was built another way (a leaf, a mod, a shift): the end_formula of it is then formula_of of
//   its polynomial, which is equal by construction. Decisions (is a size, a comparison, the decider) read the
//   polynomials only; the forms never enter equality or any answer, only what a caller writes.
// Only interval() keeps forms (the bracket proofs of canonical forms ask no intervals' forms).
struct Interval {
  PolyId lo;
  PolyId hi;
  std::optional<ExprId> lo_form;
  std::optional<ExprId> hi_form;

  [[nodiscard]] auto fields() const { return std::tie(lo, hi); }
  friend bool operator==(const Interval &a, const Interval &b) { return a.fields() == b.fields(); }
};

enum class Bound : std::uint8_t { lo, hi };

// Whether e is an integer by its form: an index formula, a bracket, a literal integer, and a sum, difference, negation,
// product, conditional or conjugate of such (1 + [i < 2], 1.0 * i, conj(i) + 1).
// O(1): set on the node from its operands as it is interned.
bool integral(const Formulas &formulas, ExprId e);

// Whether e is an Index formula up to conj: an Index, or conj of Index formulas under +, −, negation and ·
// (conj(i) − conj(j), 3 * conj(i − 2 * j) + 1). Conjugation of an Index keeps its value in a Scalar. Range and
// bound readers can use the Index value. O(1): set on the node as it is interned.
bool index_up_to_conj(const Formulas &formulas, ExprId e);

// Whether e is a polynomial with whole coefficients in Index formulas: an Index up to conj whose numbers may be whole
// decimals (2.0 * i − 1, conj(N) − 1.0). Its value is an integer, and a closed one has an Index's canonical form. A
// bracket and a conditional, integers by their forms, are none. O(1), as index_up_to_conj.
bool integer_polynomial(const Formulas &formulas, ExprId e);

// The range of a formula that is an integer by its form (integral), its free variables ranging over `scope`: a
// bracket's is [0, 1]; error.misuse for any other formula.
std::expected<std::optional<Interval>, Error> interval(Context &ctx, Formulas &formulas, ExprId e,
                                                       const Scope &scope = {});

// Whether e >= 0 at every point of `scope` (true), e < 0 at every point (false), or neither is decided (unknown), for
// an Index formula up to conj (index_up_to_conj); unknown for any other formula, which has no range. A product's sign
// is read off its factors' (the factors view, Views.h, with multiplicities), each from its range, without multiplying
// it out: k sums cost k ranges, where the product's range would cost its expansion, about k² coefficients. Where a
// factor's sign at an odd power is not decided, and for any formula that is no product, the sign is read off the
// range's ends: true where its low end is decided at least 0, false where its high end is decided below 0.
std::expected<Tri, Error> nonneg(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {});

// An end of a product's range kept as its factors (factored_interval): the product of `factors`, each at least 0 on
// the domain and with its multiplicity, negated where `negative`; `form` is that product as a formula, never expanded.
struct FactoredEnd {
  bool negative = false;
  std::vector<std::pair<PolyId, std::uint64_t>> factors;
  ExprId form;
};
struct FactoredInterval {
  FactoredEnd lo;
  FactoredEnd hi;
};

// The range of an Index formula read as a product (the factors view, Views.h), each end kept as a product of its
// factors' ends: where every factor's sign is decided from its range (as nonneg decides it), a product of factors at
// least 0 ranges from the product of their low ends to that of their high ends, and a factor at most 0 is -g with g on
// [-hi, -lo]. nullopt for a formula that is no such product, or where a factor's sign is not decided. Work: one range
// per distinct factor and the ends' forms, linear in the factors, where interval()'s ends would be the expansion.
std::expected<std::optional<FactoredInterval>, Error> factored_interval(Context &ctx, Formulas &formulas, ExprId e,
                                                                        const Scope &scope = {});

// A factored end's value where it reads no parameter, within the budget's bits for a number; nullopt otherwise.
std::expected<std::optional<Rational>, Error> constant_value(const Context &ctx, const FactoredEnd &end);

// The end of the range as a formula: its form where the form holds a literal power of a compound base, (n - 1)^200,
// whose polynomial is an expansion; else formula_of its polynomial (Canonical.h).
std::expected<ExprId, Error> end_formula(const Context &ctx, Formulas &formulas, const Interval &range, Bound end,
                                         const Budget &budget = {});

// The count of values, hi - lo + 1, written from the ends' formulas (end_formula): (n - 1)^200 + 1 stays a power. Where
// neither end keeps its form, formula_of the polynomial hi - lo + 1; a low end that is the literal 0 is left out.
std::expected<ExprId, Error> width_formula(Context &ctx, Formulas &formulas, const Interval &range,
                                           const Budget &budget = {});

// The register width of a range: bits(hi - lo + 1), shifted by -lo when lo < 0 is not excluded, where
// bits(2^a) = a, bits(2^a + c) = a + 1 for a constant 0 < c <= 2^a, bits(2^a - c) = a for a constant
// 0 <= c < 2^(a - 1), and bits(c) = ceil(log2 c) for a number c. nullopt where it keeps ceil(log2(.)) symbolic.
std::expected<std::optional<PolyId>, Error> width(Context &ctx, const Interval &range);

} // namespace marble::math
