#pragma once

// A symbol's coefficients split into one parameter factor and coefficients that read none, at this compilation's consts
// (CertifierCharacters.cpp's characters and supremum, CertifierTrace.cpp's trace bounds).

#include <optional>
#include <vector>

#include "Certify/Facts.h"
#include "Certify/Scale.h"

namespace marble::certify {

using math::XId;

// The symbol's coefficients as one parameter factor times coefficients that read none (Scale.h), at this compilation's
// consts; none where the terms' factors differ.
struct Split {
  XId scale;
  std::vector<XId> coefficients; // in the symbol's term order
};

inline std::optional<Split> split(math::ExactExprs &x, const Symbol &symbol, const math::Names &names) {
  Split out{.scale = x.number(math::Rational(1)), .coefficients = {}};
  bool first = true;
  for (const auto &[d, c] : symbol.terms) {
    const std::expected<XId, math::Error> fixed = x.with_consts(c, names);
    if (!fixed) {
      return std::nullopt;
    }
    const Scaled parts = scaled(x, *fixed);
    const std::optional<math::Rational> value = x.rational(parts.rest);
    if (value && value->is_zero()) {
      out.coefficients.push_back(parts.rest);
      continue; // no term: any factor
    }
    if (!first && out.scale != parts.scale) {
      return std::nullopt;
    }
    first = false;
    out.scale = parts.scale;
    out.coefficients.push_back(parts.rest);
  }
  return out;
}

} // namespace marble::certify
