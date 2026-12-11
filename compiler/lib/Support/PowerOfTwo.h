#pragma once

#include "marble/math/Context.h"

#include <optional>
#include <span>
#include <variant>

namespace marble::compiler {

// The exponent of an extent whose canonical value is a power of two, as an integer or a polynomial.
inline std::optional<std::variant<math::Integer, math::PolyId>> exponentOfTwo(const math::Context &ctx,
                                                                              math::PolyId p) {
  if (const std::optional<math::Rational> v = ctx.constant_value(p)) {
    if (v->denominator() == math::Integer(1) && v->sign() > 0 && math::popcount(v->numerator()) == 1) {
      return math::Integer::from_natural(math::trailing_zeros(v->numerator()));
    }
    return std::nullopt;
  }
  const std::span<const math::Term> terms = ctx.terms(p);
  if (terms.size() != 1 || terms[0].coefficient != math::Rational(1)) {
    return std::nullopt;
  }
  const std::span<const math::Factor> factors = ctx.factors(terms[0].monomial);
  if (factors.size() != 1 || factors[0].exponent != 1) {
    return std::nullopt;
  }
  const math::Symbol &s = ctx.data(factors[0].symbol);
  if (s.kind != math::SymbolKind::power || s.prime != math::Integer(2)) {
    return std::nullopt;
  }
  return s.args[0];
}

} // namespace marble::compiler
