// The atom table's entries for div and mod (AtomTable.cpp has the table): div by its defining inequalities, exact
// where its quotient is a polynomial and else scaled by m, mod in [0, m - 1], and both in [0, a] (weak).

#include "AtomEntries.h"

#include "Predicates.h"
#include "Store.h"

namespace marble::math::detail {
namespace {

// b / m exactly, for m a nonzero number times powers of primes (Laurent powers); nullopt for any other m.
std::expected<std::optional<PolyId>, Error> quotient(const Asking &a, PolyId b, PolyId m) {
  const std::span<const Term> terms = a.ctx.terms(m);
  if (terms.size() != 1) {
    return std::nullopt;
  }
  PolyId inverse = a.ctx.constant(*divide(Rational(1), terms[0].coefficient));
  for (const Factor &factor : a.ctx.factors(terms[0].monomial)) { // the arena never moves what it holds
    const Symbol &data = a.ctx.data(factor.symbol);
    if (data.kind != SymbolKind::power || !data.name.empty()) {
      return std::nullopt;
    }
    MARBLE_TRY(exponent,
               scale(a.ctx, data.args.front(), Rational(-static_cast<std::int64_t>(factor.exponent)), &a.meter));
    MARBLE_TRY(p, power_within(a.ctx, data.prime, exponent, a.meter));
    MARBLE_ASSIGN_OR_RETURN(inverse, mul_within(a.ctx, inverse, p, a.meter));
  }
  return mul_within(a.ctx, b, inverse, a.meter);
}

} // namespace

Step<std::optional<PolyId>> weak_end(const Asking &a, const Symbol &t, End end) {
  MARBLE_CO_TRY(holds, (co_await visit(&naturals, a, t.args)));
  co_return holds ? std::optional(end == End::low ? kZero : t.args[0]) : std::nullopt;
}

// div(a, m)'s ends for m >= 1. The scaled end (the defining inequality times m) always applies. Where the quotient is
// an integer-valued polynomial P plus a constant q (the domain writes (1/2) 2^n as 2^(n - 1)), the exact ends are
// P + ceil(q) and P + floor(q); otherwise, over a number m, the quotient itself is an end, if not the tightest
// (floor(a / m) >= (a - m + 1) / m). Over a power such as 2^n the quotient holds 2^(-n), which the decider cannot
// sign, so only the scaled end serves: multiplied through, div(-1, 2^n) <= -1.
Step<Ends> div_ends(const Asking &a, const Symbol &t, End end) {
  const PolyId m = t.args[1];
  MARBLE_CO_TRY(positive, (co_await at_least(a, m, constant(a.ctx, 1))));
  if (!positive) {
    co_return Ends{};
  }
  PolyId scaled = t.args[0];
  if (end == End::low) {
    MARBLE_CO_TRY(spread, sub_within(a.ctx, t.args[0], m, &a.meter));
    MARBLE_CO_ASSIGN_OR_RETURN(scaled, add_within(a.ctx, spread, constant(a.ctx, 1), &a.meter));
  }
  Ends out{.scaled = Scaled{.m = m, .end = scaled}};
  MARBLE_CO_TRY(exact, quotient(a, scaled, m));
  if (!exact.has_value()) {
    co_return out;
  }
  const Rational q = constant_term(a.ctx, *exact);
  MARBLE_CO_TRY(part, sub_within(a.ctx, *exact, a.ctx.constant(q), &a.meter));
  MARBLE_CO_TRY(integer, integer_everywhere(a.ctx, a.ctx.terms(part), a.meter));
  if (!integer) {
    if (a.meter.exhausted()) {
      co_return a.meter.work_refusal("an atom's bound");
    }
    out.exact = a.ctx.constant_value(m).has_value() ? exact : std::nullopt;
    co_return out;
  }
  MARBLE_CO_ASSIGN_OR_RETURN(
      out.exact, add_within(a.ctx, part, a.ctx.constant(end == End::low ? -floor(-q) : floor(q)), &a.meter));
  co_return out;
}

Step<std::optional<PolyId>> mod_end(const Asking &a, const Symbol &t, End end) {
  MARBLE_CO_TRY(positive, (co_await at_least(a, t.args[1], constant(a.ctx, 1))));
  if (!positive) {
    co_return std::nullopt;
  }
  co_return end == End::low ? kZero : sub_within(a.ctx, t.args[1], constant(a.ctx, 1), &a.meter);
}

} // namespace marble::math::detail
