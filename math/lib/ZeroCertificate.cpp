// The exact certificate of the zero summand (ZeroCertificate.h): each norm bound comes from the top root of a weighted
// Gram matrix's characteristic polynomial, charged by the matrix's size and entries before it is computed.

#include "ZeroCertificate.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include "Metered.h"
#include "TopRoot.h"

namespace marble::math::detail {

bool is_symmetric(const RationalMatrix &m) {
  for (std::size_t i = 0; i < m.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (m[i][j] != m[j][i]) {
        return false;
      }
    }
  }
  return true;
}

std::expected<Rational, Error> weighted_bound(const Context &ctx, const RationalMatrix &m,
                                              const std::vector<Rational> &w) {
  const std::size_t n = m.size();
  const std::uint64_t l = limbs(m);
  MARBLE_RETURN_IF_ERROR(meter_of(ctx).spend_ops(
      SaturatingCount(n) * n * n * (gcd_ops(2 * l, 2 * l) + product_ops(l, l)), "the zero summand's certificate"));
  RationalMatrix gram(n, std::vector<Rational>(n));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t r = 0; r < n; ++r) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
        gram[i][j] += m[r][i] * w[r] * m[r][j];
      }
      gram[i][j] *= w[i];
    }
  }
  const std::uint64_t g = limbs(gram);
  MARBLE_TRY(top, top_root(ctx, gram, true, SaturatingCount(n) * n * n * n * g * g));
  if (!top.sqrt_bound.has_value()) {
    return internal_error("the bound asked for is made");
  }
  return *top.sqrt_bound;
}

std::expected<Rational, Error> certified_bound(const Context &ctx, const RationalMatrix &k,
                                               const std::vector<Rational> &moduli, const RationalMatrix &z) {
  const std::size_t n = k.size();
  const std::vector<Rational> ones(n, Rational(1));
  Rational bound(0);
  for (const Rational &e : moduli) {
    RationalMatrix m = z;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        m[i][j] += e * k[i][j];
      }
    }
    MARBLE_TRY(each, weighted_bound(ctx, m, ones));
    bound = std::max(bound, each);
  }
  return bound;
}

} // namespace marble::math::detail
