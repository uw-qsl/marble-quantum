#include "ExactNumbers.h"

#include "Cost.h"

#include <limits>

#include <flint/fmpz.h>
#include <flint/ulong_extras.h>

namespace marble::math::detail {

SquareSplit split_square(const Integer &n) {
  SquareSplit out{.square = Integer(1), .free = Integer(1)};
  Integer rest = abs(n);
  if (rest.is_zero()) {
    return SquareSplit{.square = Integer(0), .free = Integer(1)};
  }
  for (unsigned long p = 2; p < kSquareTrialBound; p = n_nextprime(p, 1)) {
    const Integer prime(static_cast<std::int64_t>(p));
    if (prime * prime > rest) { // what is left has no square factor: it is 1 or a prime
      break;
    }
    Integer q;
    const slong times = fmpz_remove(q.raw(), rest.raw(), prime.raw());
    if (times > 0) {
      rest = q;
      Integer half; // prime^(times / 2) by squaring: one product of its size, not times / 2 of growing ones
      fmpz_pow_ui(half.raw(), prime.raw(), static_cast<ulong>(times / 2));
      out.square *= half;
      if (times % 2 == 1) {
        out.free *= prime;
      }
    }
  }
  if (fmpz_is_square(rest.raw()) != 0) {
    Integer r;
    fmpz_sqrt(r.raw(), rest.raw());
    out.square *= r;
  } else {
    out.free *= rest;
  }
  return out;
}

SaturatingCount split_square_ops(const Integer &n) {
  const std::uint64_t l = limbs(n.bits());
  return SaturatingCount(kSquareTrialBound) * l + product_ops(l, l);
}

Rational fraction_part(const Rational &r) {
  Integer floor;
  fmpz_fdiv_q(floor.raw(), r.numerator().raw(), r.denominator().raw());
  return r - Rational(floor);
}

std::optional<Rational> power(const Rational &q, const Integer &k, const Budget &budget) {
  const std::optional<std::uint64_t> magnitude = abs(k).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!magnitude.has_value()) {
    return std::nullopt;
  }
  const std::expected<Rational, Error> out = pow(q, *magnitude, budget); // by squaring, refused past the bits
  if (!out.has_value()) {
    return std::nullopt;
  }
  if (k.sign() < 0) {
    return out->is_zero() ? Rational(0) : *Rational::fraction(out->denominator(), out->numerator());
  }
  return *out;
}

} // namespace marble::math::detail
