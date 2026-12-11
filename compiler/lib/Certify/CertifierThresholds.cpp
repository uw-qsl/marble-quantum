// The sizes from which a circulant's rules hold (Thresholds.h): a character at the fraction p/2^j of the turn is a
// frequency of a cyclic shift on m points only where 2^j divides m.

#include <utility>

#include "Certify/Decided.h"
#include "Certify/Facts.h"
#include "Certify/Thresholds.h"
#include "marble/math/Denotation.h"

namespace marble::certify {

std::optional<math::XId> asIndicator(math::ExactExprs &x, Failures &failures, const Thresholds &from) {
  std::vector<math::XId> factors;
  math::Context &ctx = x.context();
  for (const auto &[name, least] : from) {
    const std::optional<math::SymbolId> p = failures.keep(ctx.param(name));
    const std::optional<math::PolyId> slack =
        p ? failures.keep(ctx.sub(ctx.symbol(*p), ctx.constant(math::Rational(least - math::Integer(1)))))
          : std::nullopt;
    if (!slack) {
      return std::nullopt; // a factor left out would claim the rule below its threshold
    }
    factors.push_back(x.positive(x.size(*slack)));
  }
  const math::XId indicator = factors.empty() ? x.number(math::Rational(1)) : x.mul(factors);
  // its builders hold their node and return it even past a refusal (ExactExprs::make): then it is no indicator
  return ctx.meter_refused() ? std::nullopt : std::optional(indicator);
}

// From where m is divisible by 2^bits, by its terms, each a multiple of it: a coefficient 2^v·(odd)/(a power of 2)
// times parameters (integers) and at most one power 2^(k·e) of the prime 2 is, where v + k·e ≥ bits: at every size for
// a number e, and from p ≥ ⌈(bits − v − k·b)/(k·a)⌉ for e = a·p + b, a > 0 (so 2^(n + 1), 4·2^n and 2·N are even from
// n ≥ 0, 2^n from n ≥ 1; 2^n is divisible by 2^j from n ≥ j). Its thresholds; nullopt where a term is
// not shown divisible.
std::optional<Thresholds> divisibleFrom(const math::Context &ctx, math::PolyId m, std::uint32_t bits) {
  Thresholds from;
  for (const math::Term &term : ctx.terms(m)) {
    const math::Integer &top = term.coefficient.numerator();
    const math::Integer &bottom = term.coefficient.denominator();
    const auto twos = [](const math::Integer &k) { return static_cast<std::int64_t>(math::trailing_zeros(k)); };
    if (bottom != math::power2(math::trailing_zeros(bottom))) {
      return std::nullopt; // an odd denominator: the term need not be an integer
    }
    const std::int64_t v = twos(top) - twos(bottom);
    std::optional<PowerOfTwo> two; // 2^(a·p + b), to the factor's exponent k
    std::uint32_t k = 1;
    for (const math::Factor &f : ctx.factors(term.monomial)) {
      const math::Symbol &sym = ctx.data(f.symbol);
      if (sym.kind == math::SymbolKind::param) {
        continue;
      }
      std::optional<PowerOfTwo> power = powerOfTwo(ctx, sym);
      if (!power || two || !power->slope.is_integer() || !power->offset.is_integer() || power->slope.sign() < 0) {
        return std::nullopt;
      }
      two = std::move(power);
      k = f.exponent;
    }
    if (!two) { // no power of 2: the coefficient's twos alone
      if (std::cmp_less(v, bits)) {
        return std::nullopt;
      }
      continue;
    }
    // k·a·p ≥ need = bits − v − k·b
    const math::Integer need =
        math::Integer(static_cast<std::int64_t>(bits) - v) - math::Integer(k) * two->offset.numerator();
    if (two->param.empty()) { // a number: divisible at every size or at none
      if (need.sign() > 0) {
        return std::nullopt;
      }
      continue;
    }
    const math::Integer step = math::Integer(k) * two->slope.numerator(); // > 0: a parameter's, a negative declined
    if (need.sign() > 0) { // p ≥ ⌈need / step⌉, in integers of any size (an offset of 2^100 is a threshold too)
      from = laterOf(std::move(from), {{two->param, math::denotation::div(need + step - math::Integer(1), step)}});
    }
  }
  return from;
}

} // namespace marble::certify
