// Inverses as a meadow: with s/0 = 0 the scalars form a zero-totalized field (a meadow), whose equations are those
// that hold in every such field:
//   - per atom x of a monomial, x^a · inv(x)^b (a, b ≥ 1) is x^(a−b) for a > b, inv(x)^(b−a) for b > a, and x · inv(x)
//     for a = b, the indicator [x ≠ 0], idempotent. At x ≠ 0 both sides are x^(a−b); at x = 0 both are 0.
//   - x · inv(x) is 1 only where x ≠ 0 is proved: by its form for exp atoms, im and π (never 0), and at a quotient's
//     site for the atoms of a divisor proved nonzero there, its canonical form written back (equal divisors alike)
//     (range analysis for an index divisor, the facts for a scalar one: exp, sqrt of an index ≥ 1, im, π,
//     nonzero literals, products and powers of those). Never a const or a scalar table's entry: normalization reads no
//     data. Proved under the scope, not under a path's brackets.
// Under the injected fault formula-eq-total, x · inv(x) is always 1: the unsound rule, which fails at x = 0.

#include "marble/math/TraversalFrame.h"

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "Predicates.h"
#include "marble/math/Canonical.h"
#include "marble/math/Faults.h"

namespace marble::math::detail {

bool Canonicalizer::never_zero(SymbolId x) const {
  const Symbol &data = ctx_.data(x);
  return data.kind == SymbolKind::opaque &&
         (data.op == OpaqueOp::exp || data.op == OpaqueOp::im || data.op == OpaqueOp::pi);
}

// The atom an inv atom inverts, where its argument is one.
std::optional<SymbolId> Canonicalizer::inverted_atom(SymbolId s) const {
  const Symbol &data = ctx_.data(s);
  return data.kind == SymbolKind::opaque && data.op == OpaqueOp::inv ? ctx_.as_symbol(data.args.front()) : std::nullopt;
}

bool Canonicalizer::meadow_rewrites(std::span<const Factor> factors) const {
  const bool total = fault_on(Fault::formula_eq_total);
  for (const Factor &factor : factors) {
    const std::optional<SymbolId> x = inverted_atom(factor.symbol);
    if (!x) {
      continue;
    }
    const auto found = std::ranges::find(factors, *x, &Factor::symbol);
    if (found == factors.end()) {
      continue;
    }
    if (total || never_zero(*x) || proved_.contains(x->value()) || found->exponent != 1 || factor.exponent != 1) {
      return true;
    }
  }
  return false;
}

void Canonicalizer::meadow_reduce(std::vector<Factor> &factors) const {
  const bool total = fault_on(Fault::formula_eq_total);
  for (Factor &inverse : factors) {
    const std::optional<SymbolId> x = inverted_atom(inverse.symbol);
    if (!x || inverse.exponent == 0) {
      continue;
    }
    const auto found = std::ranges::find(factors, *x, &Factor::symbol);
    if (found == factors.end() || found->exponent == 0) {
      continue;
    }
    const std::uint32_t both = std::min(inverse.exponent, found->exponent);
    const bool cancels = total || never_zero(*x) || proved_.contains(x->value());
    const bool equal = inverse.exponent == found->exponent;
    const std::uint32_t taken = cancels || !equal ? both : both - 1; // a = b: x · inv(x) kept, the indicator
    inverse.exponent -= taken;
    found->exponent -= taken;
  }
}

Canonicalizer::Step<bool> Canonicalizer::proved_nonzero(ExprId e) {
  const Formula &f = node(formulas_, e); // the arena never moves what it holds
  if (f.op == FormulaOp::rational) {
    co_return !f.number.is_zero();
  }
  if (f.op == FormulaOp::exp || f.op == FormulaOp::im || f.op == FormulaOp::pi) { // checked before im and π unfold
    co_return true;
  }
  if (is_defined(f.op)) {
    MARBLE_CO_TRY(definition, unfold(formulas_, e));
    co_return (co_await visit(&Canonicalizer::proved_nonzero, this, definition));
  }
  if (sort(formulas_, e) == Sort::index) { // range analysis under the scope: e ≥ 1 or e ≤ −1
    MARBLE_CO_TRY(range, (co_await ranges_.range_of(e)));
    if (!range) {
      co_return false;
    }
    const PolyId one = ctx_.constant(Rational(1));
    MARBLE_CO_TRY(above, sub_within(ctx_, range->lo, one, &meter_));
    if (ranges_.nonneg(above) == Tri::true_) {
      co_return true;
    }
    MARBLE_CO_TRY(minus_hi, scale(ctx_, range->hi, Rational(-1), &meter_));
    MARBLE_CO_TRY(below, sub_within(ctx_, minus_hi, one, &meter_));
    co_return ranges_.nonneg(below) == Tri::true_;
  }
  if (f.op == FormulaOp::sqrt) { // of an index ≥ 1
    if (sort(formulas_, f.args[0]) != Sort::index) {
      co_return false;
    }
    MARBLE_CO_TRY(range, (co_await ranges_.range_of(f.args[0])));
    if (!range) {
      co_return false;
    }
    MARBLE_CO_TRY(above, sub_within(ctx_, range->lo, ctx_.constant(Rational(1)), &meter_));
    co_return ranges_.nonneg(above) == Tri::true_;
  }
  if (f.op == FormulaOp::mul || f.op == FormulaOp::quotient) { // a / b ≠ 0 where both are: b ≠ 0 makes it a·b⁻¹
    for (const ExprId arg : f.args) {
      MARBLE_CO_TRY(nonzero, (co_await visit(&Canonicalizer::proved_nonzero, this, arg)));
      if (!nonzero) {
        co_return false;
      }
    }
    co_return true;
  }
  if (f.op == FormulaOp::pow) { // a nonzero base's power, an integer's (whose 0 below 0 no true path reaches) or a
                                // principal one
    co_return (co_await visit(&Canonicalizer::proved_nonzero, this, f.args[0]));
  }
  co_return false; // a const, a table's entry, a sum, a bracket, a log...: not proved
}

Canonicalizer::Step<bool> Canonicalizer::proved_nonzero_once(ExprId divisor) {
  // A divisor that reads no bound variable is asked under the scope alone: the same answer at every quotient over it.
  // An answer is kept where no budget cut its work (no refusal, no decision stopped at its limit): "not proved" made
  // under a cut is the cut's, which a later question with more work may settle.
  const bool shared = indexPowers_ == IndexPowers::compact && formulas_.arena().at(divisor).free_bound == 0;
  auto &answers = ctx_.store().nonzero_divisors;
  const std::uint64_t key = pair_key(divisor.value(), *scope_id_);
  if (shared) {
    if (const auto found = answers.find(key); found != answers.end()) {
      co_return found->second;
    }
  }
  const std::uint64_t undecided = ctx_.undecided();
  MARBLE_CO_TRY(nonzero, (co_await visit(&Canonicalizer::proved_nonzero, this, divisor)));
  if (shared && !meter_.exhausted() && ctx_.undecided() == undecided) {
    answers.memoize(key, nonzero);
  }
  co_return nonzero;
}

std::expected<PolyId, Error> Canonicalizer::nonzero_form(PolyId b) {
  if (ctx_.sort(b) == Sort::index || ctx_.content(b).is_zero()) {
    return b;
  }
  MARBLE_TRY(unit, divide(Rational(1), ctx_.content(b)));
  MARBLE_TRY(primitive, scale(ctx_, b, unit, &meter_));
  std::expected<PolyId, Error> index = as_index(ctx_, primitive, meter_);
  if (!index.has_value()) {
    if (index.error().code != ErrorCode::misuse && index.error().code != ErrorCode::domain) {
      return std::unexpected(index.error());
    }
    return b; // an atom not an integer, or a value not one: the facts on b as it is
  }
  return *index;
}

Canonicalizer::Step<PolyId> Canonicalizer::quotient(PolyId a, PolyId b) {
  // b ≠ 0 proved of the canonical divisor written back (formula_of), not of its formula as written: equal divisors give
  // equal quotients however they were written
  bool nonzero = false;
  MARBLE_CO_TRY(form, nonzero_form(b));
  if (std::expected<ExprId, Error> written = formula_of(ctx_, formulas_, form, ctx_.budget()); written.has_value()) {
    MARBLE_CO_ASSIGN_OR_RETURN(nonzero, (co_await visit(&Canonicalizer::proved_nonzero_once, this, *written)));
  } else if (written.error().code == ErrorCode::budget_exceeded) {
    co_return std::unexpected(written.error());
  }
  if (nonzero && a == b) {
    co_return ctx_.constant(Rational(1), Sort::scalar);
  }
  MARBLE_CO_TRY(inverted, inverse(b));
  if (!nonzero || ctx_.terms(b).size() != 1) {
    co_return product(a, inverted);
  }
  // b = c·Πx^e ≠ 0: each atom x ≠ 0, so the product cancels x · inv(x) here
  const ankerl::unordered_dense::set<std::uint32_t> before = proved_;
  for (const Factor &factor : ctx_.factors(ctx_.terms(b).front().monomial)) {
    proved_.insert(factor.symbol.value());
  }
  std::expected<PolyId, Error> out = product(a, inverted);
  proved_ = before;
  co_return out;
}

} // namespace marble::math::detail
