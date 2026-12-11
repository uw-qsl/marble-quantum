// Closed forms of a geometric sum in its canonical form (Canonical.h): over one axis of a size E,
// Σ_{x<E} c^(e·(a·x + b)) = c^(e·b)·(c^(e·a·E) − 1)/(c^(e·a) − 1), for c^X a prime's power or an integer c ≥ 2 to an
// Index power, whose exponent X = a·x + b is linear in the sum's variable (a a nonzero integer, b reading no
// variable). Sound at every point of the domain: E is a size, at least 1, p^(e·a) ≠ 1, and the identity holds for
// every integer E ≥ 0. The opaque pow(c, X) is an integer power, 0 where X < 0 (the fraction there is the number
// power's), so it is closed only where X is decided at least 0 at both ends of the range, which suffices because X is
// linear in x. The powers stay symbols, so a sum over 2^n values is a form in the sizes, never its terms (a target
// past 2^64 still has its value).

#include "Canonicalizer.h"
#include "Evaluator.h"
#include "Metered.h"

namespace marble::math::detail {

std::expected<std::optional<PolyId>, Error> Canonicalizer::geometric_count(std::span<const PolyId> shape,
                                                                           MonomialId inside) {
  using Out = std::optional<PolyId>;
  const std::span<const Factor> factors = ctx_.factors(inside);
  if (shape.size() != 1 || factors.size() != 1) {
    return Out();
  }
  const Symbol &s = ctx_.data(factors[0].symbol);
  // c^X: a prime's power symbol, or the opaque pow(c, X) of an integer c ≥ 2 (an Index power of the variable)
  Integer base(0);
  PolyId exponent;
  const bool opaque = s.kind == SymbolKind::opaque;
  if (s.kind == SymbolKind::power && s.name.empty() && s.args.size() == 1 && Integer(2) <= s.prime) {
    base = s.prime;
    exponent = s.args[0];
  } else if (s.kind == SymbolKind::opaque && s.op == OpaqueOp::pow && s.args.size() == 2) {
    const std::optional<Rational> c = ctx_.constant_value(s.args[0]);
    if (!c.has_value() || !c->is_integer() || c->numerator() < Integer(2)) {
      return Out();
    }
    base = c->numerator();
    exponent = s.args[1];
  } else {
    return Out();
  }
  // X = a·x + b: a, the coefficient of the variable alone; b, the terms that read no variable
  Rational a(0);
  std::vector<Term> rest;
  for (const Term &t : ctx_.terms(exponent)) {
    const std::span<const Factor> fs = ctx_.factors(t.monomial);
    const bool variable = fs.size() == 1 && fs[0].exponent == 1 && ctx_.data(fs[0].symbol).kind == SymbolKind::var &&
                          ctx_.store().symbols[fs[0].symbol.value()].free_bound == 1 &&
                          component(ctx_.data(fs[0].symbol), 1) == std::optional<std::size_t>(0);
    if (variable) {
      a += t.coefficient;
      continue;
    }
    for (const Factor &f : fs) {
      if (ctx_.data(f.symbol).kind == SymbolKind::var) {
        return Out(); // b reads a variable, or X is not linear in x
      }
    }
    rest.push_back(t);
  }
  if (a.is_zero() || !a.is_integer()) {
    return Out();
  }
  const Integer e(static_cast<std::int64_t>(factors[0].exponent));
  const Integer q = a.numerator() * e;                                   // the ratio p^q, q ≠ 0
  MARBLE_TRY(b, sum_terms(ctx_, std::move(rest), Sort::index, &meter_)); // an exponent is an Index
  if (opaque) { // X ≥ 0 at x = 0 and x = E − 1, else the closed form adds fractions: Σ_{j<5} 4·2^(2 − j) is 28, not 31
    MARBLE_TRY(top, sum_within(ctx_, std::vector<PolyId>{shape[0], ctx_.constant(Rational(-1), Sort::index)}, &meter_));
    MARBLE_TRY(span, scale(ctx_, top, a, &meter_));
    MARBLE_TRY(last, sum_within(ctx_, std::vector<PolyId>{span, b}, &meter_));
    MARBLE_TRY(first_nonneg, proved_nonneg(ctx_, b, meter_));
    MARBLE_TRY(last_nonneg, proved_nonneg(ctx_, last, meter_));
    if (!first_nonneg || !last_nonneg) {
      return Out();
    }
  }
  MARBLE_TRY(eb, scale(ctx_, b, Rational(e), &meter_));
  // a power the polynomials do not hold (an exponent that is itself a power: c^(2^n)) leaves the sum as it is
  const auto power = [&](PolyId exponent) -> std::expected<std::optional<PolyId>, Error> {
    std::expected<PolyId, Error> p = ctx_.power(PowerBase(base), exponent);
    if (p.has_value()) {
      return std::optional(*p);
    }
    if (p.error().code == ErrorCode::domain || p.error().code == ErrorCode::misuse) {
      return std::optional<PolyId>();
    }
    return std::unexpected(p.error());
  };
  MARBLE_TRY(lead, power(eb));
  MARBLE_TRY(qe, scale(ctx_, shape[0], Rational(q), &meter_));
  MARBLE_TRY(top, power(qe));
  if (!lead || !top) {
    return Out();
  }
  MARBLE_TRY(numerator, sum_within(ctx_, std::vector<PolyId>{*top, ctx_.constant(Rational(-1))}, &meter_));
  MARBLE_TRY(ratio, ctx_.power(PowerBase(base), ctx_.constant(Rational(q), Sort::index)));
  const std::optional<Rational> r = ctx_.constant_value(ratio);
  if (!r.has_value() || *r == Rational(1)) {
    return Out();
  }
  MARBLE_TRY(scaled, scale(ctx_, numerator, *divide(Rational(1), *r - Rational(1)), &meter_)); // r ≠ 1
  MARBLE_TRY(out, product(*lead, scaled));
  return Out(out);
}

} // namespace marble::math::detail
