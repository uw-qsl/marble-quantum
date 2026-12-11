// Sums of polynomials over an interval of an index (PolySums.h).

#include "Certify/PolySums.h"

#include <algorithm>

#include "marble/math/PolynomialSum.h"

namespace marble::certify {

using math::Integer;
using math::PolyId;
using math::Rational;

std::optional<IndexPoly> monomial(math::Context &ctx, std::uint32_t power) {
  if (power >= ctx.budget().closed_sum_degree || power >= ctx.budget().value_size) {
    return std::nullopt;
  }
  IndexPoly out(power, ctx.constant(Rational(0)));
  out.push_back(ctx.constant(Rational(1)));
  return out;
}

std::expected<IndexPoly, math::Error> times(math::Context &ctx, const IndexPoly &a, const IndexPoly &b) {
  if (a.empty() || b.empty()) {
    return IndexPoly{};
  }
  const std::size_t count = a.size() + b.size() - 1;
  if (count > ctx.budget().value_size) {
    return math::fail(math::ErrorCode::domain, "the coefficient array is too large to build");
  }
  const PolyId zero = ctx.constant(Rational(0));
  IndexPoly out(count, zero);
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] == zero) {
      continue;
    }
    for (std::size_t j = 0; j < b.size(); ++j) {
      if (b[j] == zero) {
        continue;
      }
      const std::expected<PolyId, math::Error> product = ctx.mul(a[i], b[j]);
      const std::expected<PolyId, math::Error> sum = product ? ctx.add(out[i + j], *product) : product;
      if (!sum) {
        return std::unexpected(sum.error());
      }
      out[i + j] = *sum;
    }
  }
  return out;
}

std::expected<IndexPoly, math::Error> plus(math::Context &ctx, const IndexPoly &a, const IndexPoly &b) {
  IndexPoly out(std::max(a.size(), b.size()), ctx.constant(Rational(0)));
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::expected<PolyId, math::Error> sum =
        ctx.add(i < a.size() ? a[i] : ctx.constant(Rational(0)), i < b.size() ? b[i] : ctx.constant(Rational(0)));
    if (!sum) {
      return std::unexpected(sum.error());
    }
    out[i] = *sum;
  }
  return out;
}

std::expected<IndexPoly, math::Error> shifted(math::Context &ctx, const IndexPoly &p, const Integer &d) {
  if (d.is_zero()) {
    return p;
  }
  // p(i + d) = Σ_k p_k·(i + d)^k = Σ_k p_k·Σ_m C(k, m)·d^(k − m)·i^m
  const PolyId zero = ctx.constant(Rational(0));
  IndexPoly out(p.size(), zero);
  for (std::size_t k = 0; k < p.size(); ++k) {
    if (p[k] == zero) {
      continue;
    }
    Integer power(1); // d^(k − m), m from k down to 0
    Integer choose(1);
    for (std::size_t m = k + 1; m-- > 0;) {
      const std::expected<PolyId, math::Error> term = ctx.scale(p[k], Rational(choose * power));
      const std::expected<PolyId, math::Error> sum = term ? ctx.add(out[m], *term) : term;
      if (!sum) {
        return std::unexpected(sum.error());
      }
      out[m] = *sum;
      if (m != 0) {
        choose = math::divexact(choose * Integer(static_cast<std::int64_t>(m)),
                                Integer(static_cast<std::int64_t>(k - m + 1)));
        power *= d;
      }
    }
  }
  return out;
}

} // namespace marble::certify
