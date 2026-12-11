#include "marble/math/Dyadic.h"

#include <limits>

#include <flint/arb.h>
#include <flint/fmpq.h>

namespace marble::math {

Dyadic Dyadic::of(const Integer &v) {
  Dyadic out;
  arf_set_fmpz(out.value_, v.raw());
  return out;
}

Dyadic Dyadic::infinity() {
  Dyadic out;
  arf_pos_inf(out.value_);
  return out;
}

Dyadic Dyadic::negative_infinity() {
  Dyadic out;
  arf_neg_inf(out.value_);
  return out;
}

namespace {

// The bits a ball's end is read at: its midpoint's and 64 more, so that an end is the midpoint less or plus the radius
// exactly wherever the radius lies within them, and rounded outward past them (a radius whose exponent lies far below
// the midpoint's would take as many bits as their distance: a count's ball near 2^(2^60)).
slong endBits(const RealBall &ball) { return arf_bits(arb_midref(ball.raw())) + 64; }

} // namespace

Dyadic Dyadic::lower_end(const RealBall &ball) {
  if (arb_is_finite(ball.raw()) == 0) {
    return negative_infinity();
  }
  Dyadic out;
  arb_get_lbound_arf(out.value_, ball.raw(), endBits(ball));
  return out;
}

Dyadic Dyadic::upper_end(const RealBall &ball) {
  if (arb_is_finite(ball.raw()) == 0) {
    return infinity();
  }
  Dyadic out;
  arb_get_ubound_arf(out.value_, ball.raw(), endBits(ball));
  return out;
}

namespace {

slong precisionOf(long bits) { return bits == Dyadic::kExact ? ARF_PREC_EXACT : static_cast<slong>(bits); }

} // namespace

Dyadic Dyadic::sum(const Dyadic &a, const Dyadic &b, long bits, Round way) {
  if (arf_is_inf(a.value_) != 0 && arf_is_inf(b.value_) != 0 && arf_sgn(a.value_) != arf_sgn(b.value_)) {
    return way == Round::down ? negative_infinity() : infinity();
  }
  Dyadic out;
  arf_add(out.value_, a.value_, b.value_, precisionOf(bits), way == Round::down ? ARF_RND_FLOOR : ARF_RND_CEIL);
  return out;
}

Dyadic Dyadic::product(const Dyadic &a, const Dyadic &b, long bits, Round way) {
  if ((arf_is_inf(a.value_) != 0 && arf_is_zero(b.value_) != 0) ||
      (arf_is_zero(a.value_) != 0 && arf_is_inf(b.value_) != 0)) {
    return way == Round::down ? negative_infinity() : infinity();
  }
  Dyadic out;
  // the product exactly, then rounded: arf_mul's own rounding of a product with a power of two rounded toward 0
  arf_mul(out.value_, a.value_, b.value_, ARF_PREC_EXACT, ARF_RND_DOWN);
  if (bits != kExact) {
    arf_set_round(out.value_, out.value_, static_cast<slong>(bits), way == Round::down ? ARF_RND_FLOOR : ARF_RND_CEIL);
  }
  return out;
}

Dyadic Dyadic::rounded(long bits, Round way) const {
  Dyadic out;
  arf_set_round(out.value_, value_, static_cast<slong>(bits), way == Round::down ? ARF_RND_FLOOR : ARF_RND_CEIL);
  return out;
}

Dyadic Dyadic::operator-() const {
  Dyadic out;
  arf_neg(out.value_, value_);
  return out;
}

std::optional<std::int64_t> Dyadic::exponent() const {
  if (arf_is_finite(value_) == 0 || arf_is_zero(value_) != 0 || COEFF_IS_MPZ(*ARF_EXPREF(value_)) != 0) {
    return std::nullopt;
  }
  return static_cast<std::int64_t>(*ARF_EXPREF(value_)); // arf's exponent: |v| = 0.1m·2^e, as frexp's
}

std::uint64_t Dyadic::leading_bits(unsigned bits) const {
  if (bits == 0 || arf_is_finite(value_) == 0 || arf_is_zero(value_) != 0) {
    return 0;
  }
  arf_t top;
  arf_init(top);
  arf_abs(top, value_);
  // |v| to `bits` significant bits, truncated; then scaled so that its leading one is bit bits − 1
  arf_set_round(top, top, static_cast<slong>(bits), ARF_RND_DOWN);
  fmpz_t exponent;
  fmpz_init(exponent);
  fmpz_set(exponent, ARF_EXPREF(top));
  fmpz_neg(exponent, exponent);
  fmpz_add_si(exponent, exponent, static_cast<slong>(bits));
  arf_mul_2exp_fmpz(top, top, exponent); // in [2^(bits − 1), 2^bits), an integer
  const auto out = static_cast<std::uint64_t>(arf_get_si(top, ARF_RND_DOWN));
  fmpz_clear(exponent);
  arf_clear(top);
  return out;
}

std::optional<Rational> Dyadic::rational(std::uint64_t mostBits) const {
  if (arf_is_finite(value_) == 0) {
    return std::nullopt;
  }
  Integer mantissa;
  Integer exponent;
  arf_get_fmpz_2exp(mantissa.raw(), exponent.raw(), value_); // v = mantissa·2^exponent
  const std::optional<std::int64_t> shift = exponent.as_int64_safe_to_negate();
  if (!shift.has_value()) {
    return std::nullopt;
  }
  const auto magnitude = static_cast<std::uint64_t>(*shift < 0 ? -*shift : *shift);
  if (mantissa.bits() > mostBits || magnitude > mostBits - mantissa.bits()) {
    return std::nullopt;
  }
  Rational out(mantissa);
  if (*shift >= 0) {
    fmpq_mul_2exp(out.raw(), out.raw(), magnitude);
  } else {
    fmpq_div_2exp(out.raw(), out.raw(), magnitude);
  }
  return out;
}

} // namespace marble::math
