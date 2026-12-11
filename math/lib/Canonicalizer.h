#pragma once

// The canonical form of a formula tree (Canonical.h): the driver and binders in Canonical.cpp, the brackets in
// Brackets.cpp, the scalar atoms in Scalar.cpp. Internal to math/lib.

#include <map>
#include <optional>
#include <string_view>
#include <variant>

#include "FormulaArena.h"
#include "OpenPoly.h"
#include "Ranges.h"
#include "marble/math/Canonical.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

// `ctx` answers questions about `formulas`, and only about them: its memo is keyed by their ids. The first question
// binds the two; error.misuse when it was bound to another arena, or when a question's formula names a const or a
// table `ctx` does not declare (check_declared), so that every question about it refuses alike. `scope`, the questions'
// variables' extents as index values (index_scope).
std::expected<const IndexedScope *, Error> answer_for(Context &ctx, const Formulas &formulas,
                                                      std::initializer_list<ExprId> questions, const Scope &scope = {});

// Faulhaber's formula for the groups of one sum (CanonicalFaulhaber.cpp): S_a(E) = Σ_{x<E} x^a as a polynomial in E,
// from the Bernoulli numbers once for the sum, and each E^i and S_a(E) made once.
struct PowerSums {
  std::vector<Rational> bernoulli;                              // B_0, ..., B_top
  std::map<std::uint32_t, std::vector<Rational>> rows;          // power_sum: S_a's coefficients, as a group needs them
  std::vector<std::vector<PolyId>> extent_powers;               // per axis, E^0, E^1, ...
  std::map<std::pair<std::uint32_t, std::size_t>, PolyId> sums; // S_a(E), by a and the axis
};

// Its readings, and those of its Ranges, are steps on one explicit stack (TraversalFrame.h): a form asks for its
// operands' forms, a bracket for a range, a range for an extent's form, each with co_await, so that no nesting of
// formulas exhausts the native stack. A request (CanonicalRequests.h) is how a step asks for a form or a range: one a
// memo keeps is known at once, with no frame.
class Canonicalizer {
public:
  template <class Value> using Step = Traversal<std::expected<Value, Error>>;

  // Interns `scope`: canonical forms of formulas without free bound variables are memoized by formula and scope.
  Canonicalizer(Context *ctx, Formulas *formulas, const Scope *scope, Meter *meter,
                IndexPowers indexPowers = IndexPowers::compact);

  // The interned scope these forms are computed under (intern_scope), the key of every answer memoized per scope.
  [[nodiscard]] const std::expected<std::uint32_t, Error> &scope_id() const { return scope_id_; }
  std::expected<PolyId, Error> of(ExprId e);
  // of(e) as a request of a step (CanonicalRequests.h).
  auto form_of(ExprId e);

  // Multiply and reduce canonical parts. Single terms are multiplied at once, with their factors sorted once.
  std::expected<PolyId, Error> product_of(std::vector<PolyId> parts);
  // The range analysis under the same scope, which reads extents as these canonical forms.
  Ranges &ranges() { return ranges_; }

private:
  // of()'s question about e: its key as asked under the binders around it, whether its answer is this call's (it reads
  // a bound variable, or index powers are expanded) or the Context's, and the Context's memo keys.
  struct Question {
    FormulaUnderBinders asked;
    bool local;
    std::uint64_t in_scope;
    std::optional<std::uint64_t> in_narrowed;
  };
  // What of() does before it computes a form: an error, the form a memo keeps, or the question to compute.
  std::expected<std::variant<PolyId, Question>, Error> question(ExprId e);
  // e's form computed, its one value taken where its range is one, of its formula's sort, and kept for the question.
  Step<PolyId> computed_form(ExprId e, Question asked);
  Step<PolyId> compute(ExprId e);
  // Its range's one value, where an index operation's range on the scope is one. A request: known without the range
  // where the form is no opaque index atom of a free variable (or no formula writes it); else range_of_one_value's.
  auto one_value(PolyId form);
  Step<std::optional<PolyId>> range_of_one_value(ExprId written);
  std::expected<PolyId, Error> variable(const Formula &f);
  Step<PolyId> binder(const Formula &f);
  // A sum's canonical form, linear (CanonicalSums.cpp).
  std::expected<PolyId, Error> linear_sum(std::span<const PolyId> shape, PolyId body);
  // CanonicalFaulhaber.cpp. The exponent of each axis's variable in `inside` when it reads nothing else and the closed
  // form of `factor` times it stays within the degree and nodes budgets, else nullopt (the sum stays).
  std::optional<std::vector<std::uint32_t>> closable(std::span<const PolyId> shape, MonomialId inside, PolyId factor);
  // CanonicalGeometric.cpp. Σ over one axis of a prime's power linear in the variable, in closed form; nullopt where
  // `inside` is no such power (the sum stays, or Faulhaber closes it).
  std::expected<std::optional<PolyId>, Error> geometric_count(std::span<const PolyId> shape, MonomialId inside);
  // The Bernoulli numbers and the power sums of degree up to `top`.
  std::expected<PowerSums, Error> power_sums_to(std::uint32_t top, std::size_t axes);
  // Σ over `shape` of the monomial with these exponents: the product over the axes of S_a(E).
  std::expected<PolyId, Error> power_count(std::span<const PolyId> shape, std::span<const std::uint32_t> exponents,
                                           PowerSums &sums);
  // The binder atom op[shape](body), isum or iprod.
  std::expected<PolyId, Error> bound(OpaqueOp op, std::span<const PolyId> shape, PolyId body);
  // (-1)^x, split by x's terms (CanonicalPowers.cpp).
  std::expected<PolyId, Error> sign_power(PolyId x);
  std::expected<PolyId, Error> declared(const Formula &f, std::span<const PolyId> args); // a const or a lookup
  Step<PolyId> index_power(ExprId base, ExprId exponent);
  // a mod m for a constant past any number a and a constant m != 0: its residue (constant_residue), before mod's
  // definition a - m (a div m) keeps div(a, m), which builds no number; nullopt for any other a or m.
  Step<std::optional<PolyId>> constant_mod(ExprId a, ExprId m);

  // CanonicalNumbers.cpp: the integer operations of numbers.
  // a div m, floor(Re(a / m)): of fractions over constants an integers' div, else the floor of a / m.
  Step<PolyId> divided(PolyId a, PolyId m);
  // s^x for a number x that is no integer: the principal power.
  std::expected<PolyId, Error> principal_power(PolyId s, PolyId x);
  // A lookup (op lookup, slookup or value) at numbers: [each is an integer] times the entry at their floors.
  std::expected<PolyId, Error> subscripted(OpaqueOp op, std::span<const PolyId> args, std::string_view table);

  // Brackets.cpp.
  // [d = 0] of a difference, with d's normal form (over its content, a positive leading coefficient).
  std::expected<PolyId, Error> zero_bracket(PolyId d);
  Step<PolyId> equality(ExprId a, ExprId b); // [a = b], tuples componentwise
  Step<PolyId> less(ExprId a, ExprId b);     // [a < b]
  // a - b's canonical form, or the value of the bracket (eq or lt) when a - b is constant or range analysis decides its
  // sign.
  Step<std::variant<PolyId, bool>> gap(ExprId a, ExprId b, FormulaOp bracket);
  // Whether d != 0 at every point is proved by a divisor its terms other than the constant share, which the constant
  // is no multiple of.
  std::expected<bool, Error> apart_by_a_divisor(PolyId d);
  std::expected<PolyId, Error> over_content(PolyId d, const Rational &sign);

  // Scalar.cpp; the two scalar powers are CanonicalPowers.cpp's.
  Step<PolyId> scalar_power(ExprId base, ExprId exponent);
  std::expected<PolyId, Error> rational_power(const Rational &q, PolyId x);
  std::expected<PolyId, Error> inverse(PolyId p);                       // 1/p, with 1/0 = 0
  std::expected<PolyId, Error> conjugate(PolyId p);                     // its complex conjugate
  std::expected<PolyId, Error> transcendental(OpaqueOp op, PolyId arg); // exp, log, sqrt, with their exact values
  // transcendental where exp's argument is one term (or none): one atom, or an exact value
  std::expected<PolyId, Error> transcendental_of_one_term(OpaqueOp op, PolyId arg);
  // The products of atoms reduced: [b]^k = [b], im^2 = -1, ((-1)^m)^2 = 1, exp atoms merged, exp(a) exp(b) =
  // exp(a + b) split again by terms, and inverses as a meadow's (meadow_reduce).
  std::expected<PolyId, Error> reduce(PolyId p);

  // Meadow.cpp: x^a · inv(x)^b per atom x, as a meadow reduces it, and x · inv(x) = 1 where x ≠ 0 is proved.
  [[nodiscard]] bool never_zero(SymbolId x) const; // an exp atom, im, π
  [[nodiscard]] std::optional<SymbolId> inverted_atom(SymbolId s) const;
  [[nodiscard]] bool meadow_rewrites(std::span<const Factor> factors) const;
  void meadow_reduce(std::vector<Factor> &factors) const;
  // e ≠ 0 at every point of the scope, proved: range analysis for an index formula, facts for a scalar one.
  Step<bool> proved_nonzero(ExprId e);
  // proved_nonzero of a quotient's divisor, kept by divisor and scope where it reads no bound variable and no budget
  // cut the answer.
  Step<bool> proved_nonzero_once(ExprId divisor);
  // a / b at a quotient's site, b's atoms cancelled where b, written back as a formula, is proved nonzero.
  Step<PolyId> quotient(PolyId a, PolyId b);
  // b as range analysis reads it for b ≠ 0: a scalar b over its content (b ≠ 0 exactly where b/content ≠ 0, integer
  // coefficients) retagged index where its atoms are integers (as_index), else b.
  std::expected<PolyId, Error> nonzero_form(PolyId b);

  // Ring operations and atoms under the meter.
  std::expected<PolyId, Error> difference(PolyId a, PolyId b);
  std::expected<PolyId, Error> product(PolyId a, PolyId b);
  std::expected<PolyId, Error> opaque(OpaqueOp op, std::span<const PolyId> args, std::string_view name = {});

  Context &ctx_;
  Formulas &formulas_;
  std::expected<std::uint32_t, Error> scope_id_;
  Meter &meter_;
  IndexPowers indexPowers_;
  Ranges ranges_;
  AnswersUnderBinders<std::uint32_t> open_memo_;       // the forms of formulas that read a bound variable
  ankerl::unordered_dense::set<std::uint32_t> proved_; // atoms proved nonzero at the quotient being built (Meadow.cpp)
};

// Whether the index form p is even everywhere: each term has an integer coefficient that is even, or a factor 2^k with
// k >= 1 decided (Canonical.h's even, Canonical.cpp).
std::expected<bool, Error> even(Context &ctx, PolyId p, const Scope &scope);

// Compare canonical products when their predicates and weights can be read independently (Reads.cpp).
std::expected<std::optional<bool>, Error> equal_comparison_products(Context &ctx, const Formulas &formulas,
                                                                    Canonicalizer &canonicalizer, ExprId a, ExprId b);

// The free variables a formula reads: its canonical form's, unsorted, each once (Reads.cpp). Where a fast path answered
// (the factored reads, a comparison product's), its name in `fast_path`, if given.
std::expected<std::vector<SymbolId>, Error> read_symbols(Context &ctx, const Formulas &formulas,
                                                         Canonicalizer &canonicalizer, ExprId e,
                                                         std::string_view *fast_path = nullptr);

} // namespace marble::math::detail
