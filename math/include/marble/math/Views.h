#pragma once

// Structural views of a formula as written, for the normalization rules to match on.

#include <expected>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"

namespace marble::math {

// The condition opposite c, cancelling a negation or complementing a comparison where possible.
std::expected<ExprId, Error> negate_condition(Formulas &formulas, ExprId c);
// A Boolean condition in negation normal form, in either polarity. Comparisons use the shared
// orientation below. A negation above a connective is pushed to its leaves by De Morgan's laws.
std::expected<ExprId, Error> condition_in_negation_normal_form(const Context &ctx, Formulas &formulas, ExprId condition,
                                                               bool negate = false);
// A complemented bracket read as the one bracket it equals: an affine spelling of 1 − [c], [not c], and
// [a ≠ b], as the bracket of negate_condition(c) written in the orientation every spelling of a comparison shares
// (a > b as b < a, a ≥ b as b ≤ a, a ≠ b as not (a = b)), so that every spelling of one condition is one formula. A
// scalar one keeps its sort: 1.0 − [c] is 1.0 * [not c]. nullopt where e is no complement, or already that spelling
// ([not (a = b)], a conjunction in negation normal form).
std::expected<std::optional<ExprId>, Error> complement_as_one_bracket(const Context &ctx, Formulas &formulas, ExprId e);
// Whether this argument must remain a Boolean condition when rewriting a formula.
bool requires_bracket(FormulaOp op, std::size_t argument);

// The component pairs of two tuple literals of the same arity, in written order.
std::optional<std::vector<std::pair<ExprId, ExprId>>> pair_tuple_components(const Formulas &formulas, ExprId left,
                                                                            ExprId right);

// The factors: the flattened operands of *, with s / t read as s * (1 / t) (the factor 1 / t, sound under s / 0 = 0),
// -s as (-1) * s, [b and c] as [b] * [c] (its definition), and a bracket on a tuple equality split by the tuple law
// into its components' brackets, and if c then a else 0 as [c] * a, if c then 0 else b as [not c] * b (the
// conditional's definition with a branch 0). Factors 1 are left out; a formula that is no product is its own one
// factor. The summands do not unfold `or`.
std::expected<std::vector<ExprId>, Error> factors(Formulas &formulas, ExprId e);
// Whether the factors view reads e as a product: *, -s, [b and c], s / t, a bracket on a tuple equality, and a
// conditional with a branch 0. The one list factors() unfolds and the termination order's product view reads (the
// normalization's BodyViews.cpp, viewOf, where 1 / t is a factor of its own), so that a rule and the order see one
// product: if c then a else 0 is [c]·a to both.
bool reads_as_product(const Formulas &formulas, ExprId e);

// The summands: the flattened operands of +, with s - t read as s + (-1) * t, and a conditional with no branch 0 as
// the sum it is by its definition, of its two conditionals with a branch 0: if c then a else b is (if c then a else 0)
// + (if c then 0 else b), which the factors view reads as [c] * a and [not c] * b. A formula that is no sum is its own
// one summand. The rules and the termination order read sums as written by it: each summand a subformula, a negated
// one, or a conditional's branch under its condition.
std::expected<std::vector<ExprId>, Error> summands(Formulas &formulas, ExprId e);
// Whether the summands view reads e as a sum: +, -, and a conditional with no branch 0. The one list summands()
// unfolds and the termination order's sum view reads (the normalization's BodyViews.cpp, viewOf), so that a rule and
// the order see one sum.
bool reads_as_sum(const Formulas &formulas, ExprId e);

// The additive reading of a complement also exposes 1 and the negated indicator it excludes.
std::expected<std::vector<ExprId>, Error> summands_with_complements(Formulas &formulas, ExprId e);
// The summands up to distributivity: those, and a number times a sum (-s of one as (-1) * s, a sum over a number c as
// 1/c times it) as the sum's summands each times it (k * (a + b) = k * a + k * b). For the readers of a sum's terms
// (the exponential split, a map's modular step), not for the order: a summand such as -2 * x of -(2 * x + y) is no
// subformula, and a body rebuilt of such would hold parts the formula did not.
std::expected<std::vector<ExprId>, Error> distributed_summands(Formulas &formulas, ExprId e);

// A summand as c · a: c the product of its number factors (-a's -1 among them), a the rest, the summand itself where
// it has no number factor and the one other factor where it has one; (1, e) where two factors are no number.
std::pair<Rational, ExprId> coefficient(const Formulas &formulas, ExprId e);

// Read bit or sign equality/inequality as (1 ± (-1)^(a + b))/2. The operands must both be proved bits or both
// written signs, and the exponent is read modulo two. Declines a closed comparison or a plain comparison of axes.
std::expected<std::optional<ExprId>, Error> comparison_as_sign_sum(Context &ctx, Formulas &formulas, ExprId comparison,
                                                                   const Scope &scope = {});

// The exponent of a factor of modulus 1 at every real exponent, phase(e, m)'s e or (-1)^e's (Splitting::unimodular);
// nullopt for any other formula.
std::optional<ExprId> unimodular_exponent(const Formulas &formulas, ExprId f);

// How the exponential split reads an exponent (components).
struct Splitting {
  // The comprehension's row and column variables: where given, the only axes (a family's index is none).
  std::optional<std::pair<std::string_view, std::string_view>> sides;
  // The factor has modulus 1 (a phase, (-1)^e), so its pieces' product costs what it does: each summand is cut into its
  // parts by the names they read, and a part reading both sides is linked only to those reading both. A real exp's
  // pieces may cost more than it: exp(-(x - y)^2), at most 1, is exp(-x^2) * exp(2xy) * exp(-y^2), whose middle reaches
  // e^(2N^2); exp(x*y - x) apart is exp(x*y) * exp(-x), e^((N - 1)^2) for its e^((N - 1)(N - 2)).
  bool unimodular = false;
  // The factor is a sign (−1)^e: e's even summands are in no group (even, Canonical.h), its pieces' product the same.
  bool parity = false;
  // Group by the two sides as a whole, in order: neither, row, column, both.
  bool by_side = false;
};

// The exponential split's groups, each as its units: s's units grouped by the connected components of the axes they
// read (two linked when their canonical forms read a common axis), in the order of their first units, those reading no
// axis one group. A unit is a distributed summand; for a unimodular factor, a summand whose parts by the names they
// read fall in two groups or more is its parts instead, each one unit: the summand's factors' summands multiplied out
// up to distributivity, those reading the same names summed, the numbers folded, a closed or one-sided factor never
// expanded: (N - 1 - i) * j is (N - 1) * j + -1 * i * j. Exact for any exponents: phase(a + b, m) = phase(a, m) *
// phase(b, m), and (-1)^t is exp(i*pi*t) for t no integer (the principal power), so (-1)^(a + b) = (-1)^a * (-1)^b. A
// group's sum is its part of s, and the units are the split's count (the termination order's splits). exp(s) is the
// product of exp(group), phase(s, m) of phase(group, m), and c^s of c^group under the rule's side condition, which is
// the caller's. exp(x + y) splits; exp(-(x - y)^2) does not, its one summand reading both; phase((N - 1 - x)*y, N) is
// phase(N*y - y, N) * phase(-x*y, N) at the sides x and y.
std::expected<std::vector<std::vector<ExprId>>, Error>
components(Context &ctx, Formulas &formulas, ExprId s, const Scope &scope = {}, const Splitting &splitting = {});

} // namespace marble::math
