#pragma once

// Canonical forms of formulas, and the questions they answer: formula equality, evenness, and which variables a
// formula reads. Forms are computed from the tree on demand and memoized; the tree itself is never replaced.

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"

namespace marble::math {

// The canonical form of an index or scalar formula, its free variables ranging over `scope`.
// - An index formula's is a polynomial whose atoms are the opaque index operations (div, the shifts, &, parity, index
//   lookups, sums and products, and the powers whose exponent is not decided nonnegative on the domain), each with
//   canonical arguments.
// - A scalar formula's is a polynomial over Q whose atoms are the scalar operations that are not ring operations: exp,
//   log, sqrt, conj, a quotient's inverse, the brackets, im, pi, consts and scalar lookups, with canonical arguments.
//   Its index parts are their own canonical forms, embedded in the scalars.
// Defined forms are unfolded; a bracket on tuples is the product of its components' (the tuple law); a bracket that
// range analysis proves under `scope` is 1 or 0. Only identities that survive the totality conventions hold: x/c * c
// is not x for a c that may be 0, and c^(a + b) is not c^a * c^b for an index base other than ±1 or a scalar base
// that may be 0. error.misuse for a tuple, which has no canonical form (its components do).
std::expected<PolyId, Error> canonical(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {});

// For p a formula's canonical form, a formula whose canonical form is p: canonical's converse, for a value built from
// an answer (a range's end become a shape's size). It sums p's terms, each its coefficient times its factors' powers,
// an atom written as its operation's formula and a bound variable as its de Bruijn index; an atom only the polynomial
// reader makes (mod, xor) becomes its defined form, an equal value. An index polynomial with fractional coefficients,
// which is integer-valued, is its integer multiple div the common denominator. The formula has p's sort: a scalar p
// whose terms are all index-sorted writes its first coefficient as a decimal (the scalar 2N as 2.0 * N, the scalar 0 as
// 0.0). Past budget.value_size, error.budget_exceeded.
std::expected<ExprId, Error> formula_of(const Context &ctx, Formulas &formulas, PolyId p, const Budget &budget = {});

// The product e as powers of its distinct factors, so that a factor shared k levels deep is f ^ (2^k), not a tree of
// its copies. Products, negations and powers to a positive integer literal are read as factors with multiplicities,
// each node once. Each distinct factor takes its canonical form under `scope` where that form's text is no larger
// (1 + 2 is 3, exp(0) is 1), but the product never takes its own, which would expand a power of a sum:
// (N + 1) * (N + 1) is (N + 1) ^ 2. The factors are written in the order first met, f ^ m for m > 1, after one
// coefficient that folds the literals (integers, decimals, quotients of two) whose powers take no more bits as values
// than as c ^ m (0 and ±1 always). The result has e's sort and equals e as a formula (the ring laws, and
// x^a·x^b = x^(a + b) for naturals a, b). Normalization writes a scale's factor so: its work is the canonical forms of
// its factors, a part of the product's.
std::expected<ExprId, Error> as_powers(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {},
                                       const Budget &budget = {});

// Whether e is even at every point, read off its canonical form: an index formula whose coefficients are all even
// integers is even, because its monomials are integers (the atoms of an index form are); 4·x·y, the form of
// (2·x − x)·(3·y + y), is one. A sign's canonical form drops such a summand from its exponent: (−1)^(2a) = 1.
std::expected<bool, Error> even(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {});

// Formula equality: equal canonical forms. Sound, and incomplete by design.
std::expected<bool, Error> equal(Context &ctx, Formulas &formulas, ExprId a, ExprId b, const Scope &scope = {});

// Whether the canonical form is zero, without materializing a product of comparisons.
std::expected<bool, Error> canonical_zero(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {});

// An axis of a variable: its name and component path, as marble_math's var symbols name them ($x.2).
struct Axis {
  std::string name;
  std::vector<std::uint32_t> path;

  [[nodiscard]] auto fields() const { return std::tie(name, path); }
  friend bool operator==(const Axis &a, const Axis &b) { return a.fields() == b.fields(); }
};

// The axes a formula reads: the free variables of its canonical form, so x - x + 2 reads none, in the canonical order
// of their symbols.
std::expected<std::vector<Axis>, Error> reads(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope = {});

// Which of a comprehension's two variables a formula reads: neither, the row's only, the column's only,
// or both. Other free variables, a family's indices, are not axes.
enum class Reading : std::uint8_t { closed, row_only, column_only, mixed };
// Whether an index formula is proved to read a free variable to a degree above one, without expanding a product of
// sums ((x + 1) * (x + 2) does). False also where the factored proof cannot decide (FactoredReads.h).
std::expected<bool, Error> proves_nonlinear_index(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope);
std::expected<Reading, Error> reading(Context &ctx, Formulas &formulas, ExprId e, std::string_view row,
                                      std::string_view column, const Scope &scope = {});
// The reading of a formula that reads `axes` (reads): what `reading` answers from them, for a caller that has them.
Reading reading_of(std::span<const Axis> axes, std::string_view row, std::string_view column);

} // namespace marble::math
