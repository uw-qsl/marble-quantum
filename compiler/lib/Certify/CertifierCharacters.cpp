// The σ₁ certificate's circulants, continued (Certifier.h): the characters at fractions p/2^j of the
// turn, and the symbol's supremum as an upper bound.

#include <format>

#include "Certify/Certifier.h"
#include "Certify/Frequency.h"
#include "Certify/Ring.h"
#include "Certify/Scale.h"
#include "Certify/SymbolSplit.h"
#include "Certify/SymbolSup.h"
#include "Certify/Thresholds.h"
#include "marble/Transforms/Faults.h"

namespace marble::certify {

using math::XId;

void Certifier::characters(const Symbol &symbol, Facts &out) {
  if (symbol.moduli.empty()) {
    return;
  }
  const math::Context &ctx = selector_.queries().context();
  // the coefficients as written, or as one parameter factor (a scale 2^n) times coefficients that read none, so that
  // lo is that factor times a modulus, and its ratio to α a number
  const std::optional<Split> parts = split(x_, symbol, values_.fixedNames());
  const bool factored = parts && x_.node(parts->scale).op != math::XOp::number;
  std::vector<XId> coefficients;
  if (factored) {
    coefficients = parts->coefficients;
  } else {
    for (const auto &[d, c] : symbol.terms) {
      coefficients.push_back(c);
    }
  }
  Samples samples;
  std::size_t t = 0;
  for (const auto &[d, c] : symbol.terms) {
    std::vector<std::uint64_t> offsets;
    for (const math::Integer &dj : d) {
      offsets.push_back(frequencyResidue(dj));
    }
    // the frequencies are searched at the size
    const std::expected<XId, math::Error> at = x_.at(coefficients[t++], values_.names(), math::Powers::open);
    if (!at || !x_.closed(*at) || !x_.evaluable(*at)) {
      return;
    }
    std::optional<std::pair<math::RealBall, math::RealBall>> ball = x_.complex_ball(*at);
    if (!ball) {
      return;
    }
    samples.offsets.push_back(std::move(offsets));
    samples.coefficients.push_back(*std::move(ball));
  }
  // j = 0 and 1 are the characters at 0 and π (circulant()); each finer fraction holds from where every modulus is
  // divisible by 2^j. The bound for each j is kept, and the best of them at every size is one more (below), so that a
  // size below 2^j has the best of the finer fractions that fit it, exactly the circulant's σ₁ where 2^n ≤
  // 2^kCharacterBits.
  std::vector<XId> fitting;
  std::string rule;
  for (unsigned j = 2; j <= kCharacterBits; ++j) {
    Thresholds from;
    bool divisible = true;
    for (const math::PolyId m : symbol.moduli) {
      const std::optional<Thresholds> where = divisibleFrom(ctx, m, j);
      divisible = divisible && where.has_value();
      if (where) {
        from = laterOf(std::move(from), *where);
      }
    }
    if (!divisible) {
      continue;
    }
    const std::vector<std::uint64_t> p = bestFrequency(samples, symbol.moduli.size(), j, kExhaustiveStarts);
    std::vector<XId> terms;
    t = 0;
    for (const auto &[d, c] : symbol.terms) {
      math::Integer turns(0); // Σ_i d_i·p_i, over 2^j
      for (std::size_t i = 0; i < p.size(); ++i) {
        turns += d[i] * math::Integer(static_cast<std::int64_t>(p[i]));
      }
      const std::expected<math::Rational, math::Error> r =
          math::Rational::fraction(math::modulo_power2(turns, j), math::power2(j));
      if (!r) {
        return;
      }
      terms.push_back(x_.mul(coefficients[t++], x_.root(*r)));
    }
    std::string where;
    for (std::size_t i = 0; i < p.size(); ++i) {
      where += (i == 0 ? "" : ", ") + std::to_string(p[i]);
    }
    const XId modulus = x_.abs(x_.add(terms));
    if (compilerFault(CompilerFault::character_below_modulus)) {
      from.clear(); // a character at a fraction the modulus has not
    }
    if (const std::optional<XId> indicator = asIndicator(x_, failures_, from)) {
      fitting.push_back(x_.mul(*indicator, modulus));
    }
    rule = std::format("the character at 2π·{}{}{}/{} on the circulant's symbol", p.size() > 1 ? "(" : "", where,
                       p.size() > 1 ? ")" : "", std::uint64_t{1} << j);
    out.lo.push_back(Bound{.value = factored ? x_.mul(magnitude(x_, parts->scale), modulus) : modulus,
                           .rule = rule,
                           .from = std::move(from)});
  }
  if (fitting.size() > 1) { // the best character that fits the size, at every size (an indicator of its threshold)
    const XId best = x_.max(fitting);
    out.lo.push_back(
        Bound{.value = factored ? x_.mul(magnitude(x_, parts->scale), best) : best,
              .rule = "the best of the characters at 2π·p/2^j, 2 ≤ j ≤ n, j ≤ " + std::to_string(kCharacterBits),
              .from = {}});
  }
}

void Certifier::supremum(const Symbol &symbol, Facts &out) {
  if (symbol.moduli.size() != 1) {
    return; // a symbol of several variables: no polynomial in one cosine
  }
  const std::optional<Split> parts = split(x_, symbol, values_.fixedNames());
  if (!parts) {
    return;
  }
  math::Stencil stencil; // every coefficient a rational times the common factor
  std::size_t t = 0;
  for (const auto &[d, c] : symbol.terms) {
    const auto offset = d.front().as_int64_safe_to_add();
    const std::optional<math::Rational> q = x_.rational(parts->coefficients[t++]);
    if (!offset || !q) {
      return;
    }
    if (!q->is_zero()) {
      if (!x_.context().spend_ops(math::SaturatingCount(1), "reading a certificate's stencil coefficient")) {
        return;
      }
      stencil.terms.emplace_back(*offset, *q);
    }
  }
  const std::optional<math::Rational> squared =
      supremumSquared(stencil, selector_.queries().dialect().getBudget().tau, x_);
  if (!squared) {
    return;
  }
  out.hi.push_back(Bound{.value = x_.mul(magnitude(x_, parts->scale), x_.sqrt(x_.number(*squared))),
                         .rule = "the symbol's supremum (the Toeplitz symbol)",
                         .from = symbol.from});
}

} // namespace marble::certify
