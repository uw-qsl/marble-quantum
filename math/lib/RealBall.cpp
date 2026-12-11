#include "marble/math/RealBall.h"

#include <string>

namespace marble::math {

std::optional<RealBall> RealBall::fromDecimal(std::string_view text) {
  RealBall value;
  // Four bits per printed character separate decimal significands. The exponent stays in Arb's factored form.
  constexpr long bitsPerDigit = 4;
  if (arb_set_str(value.raw(), std::string(text).c_str(), bitsPerDigit * static_cast<long>(text.size())) != 0 ||
      !arb_is_finite(value.raw())) {
    return std::nullopt;
  }
  return value;
}

RealBall RealBall::of(const Rational &q, long bits) {
  RealBall out;
  arb_set_fmpq(out.value_, q.raw(), bits);
  return out;
}

RealBall RealBall::of(const Rational &a, const Rational &b, const Integer &delta, long bits) {
  RealBall root;
  arb_set_fmpz(root.value_, delta.raw());
  arb_sqrt(root.value_, root.value_, bits);
  const RealBall bRoot = of(b, bits).mul(root, bits);
  if (a.sign() * b.sign() >= 0) { // a and b·√δ of one sign: the sum does not cancel
    return of(a, bits).add(bRoot, bits);
  }
  // of opposite signs: (a² − b²δ)/(a − b·√δ), the conjugate's terms of one sign and the norm exact, so that the ball
  // is as close as its precision relative to the value, however near a and −b·√δ are (a sum would be relative to |a|)
  const Rational norm = (a * a) - (b * b * Rational(delta));
  const std::optional<RealBall> quotient = of(norm, bits).div(of(a, bits).sub(bRoot, bits), bits);
  // a − b·√δ is ±(|a| + |b|·√δ), never a ball about 0; were it one, the sum, which holds the value too, serves
  return quotient.has_value() ? *quotient : of(a, bits).add(bRoot, bits);
}

RealBall RealBall::pi(long bits) {
  RealBall out;
  arb_const_pi(out.value_, bits);
  return out;
}

RealBall RealBall::add(const RealBall &o, long bits) const {
  RealBall out;
  arb_add(out.value_, value_, o.value_, bits);
  return out;
}

RealBall RealBall::sub(const RealBall &o, long bits) const {
  RealBall out;
  arb_sub(out.value_, value_, o.value_, bits);
  return out;
}

RealBall RealBall::mul(const RealBall &o, long bits) const {
  RealBall out;
  arb_mul(out.value_, value_, o.value_, bits);
  return out;
}

std::optional<RealBall> RealBall::div(const RealBall &o, long bits) const {
  if (arb_contains_zero(o.value_) != 0) {
    return std::nullopt;
  }
  RealBall out;
  arb_div(out.value_, value_, o.value_, bits);
  return out;
}

std::optional<RealBall> RealBall::acos(long bits) const {
  arb_t one;
  arb_init(one);
  arb_one(one);
  arb_t magnitude;
  arb_init(magnitude);
  arb_abs(magnitude, value_);
  const bool within = arb_le(magnitude, one) != 0; // every point in [−1, 1]
  arb_clear(magnitude);
  arb_clear(one);
  if (!within) {
    return std::nullopt;
  }
  RealBall out;
  arb_acos(out.value_, value_, bits);
  return out;
}

std::optional<RealBall> RealBall::sqrt(long bits) const {
  if (arb_is_negative(value_) != 0) {
    return std::nullopt;
  }
  RealBall out;
  arb_sqrtpos(out.value_, value_, bits); // the nonnegative part's root: a ball that straddles 0 keeps [0, √hi]
  return out;
}

RealBall RealBall::neg() const {
  RealBall out;
  arb_neg(out.value_, value_);
  return out;
}

RealBall RealBall::abs() const {
  RealBall out;
  arb_abs(out.value_, value_);
  return out;
}

RealBall RealBall::mul_2exp(long e) const {
  RealBall out;
  arb_mul_2exp_si(out.value_, value_, e);
  return out;
}

std::pair<RealBall, RealBall> RealBall::sin_cos(long bits) const {
  std::pair<RealBall, RealBall> out;
  arb_sin_cos(out.first.value_, out.second.value_, value_, bits);
  return out;
}

RealBall RealBall::past_floor_of_mid(long bits) const {
  RealBall floor;
  arf_floor(arb_midref(floor.value_), arb_midref(value_)); // an integer, exact
  return sub(floor, bits);
}

std::optional<int> RealBall::sign() const {
  if (arb_is_positive(value_) != 0) {
    return 1;
  }
  if (arb_is_negative(value_) != 0) {
    return -1;
  }
  return std::nullopt;
}

bool RealBall::overlaps(const RealBall &o) const { return arb_overlaps(value_, o.value_) != 0; }

bool RealBall::below(const RealBall &o) const { return arb_lt(value_, o.value_) != 0; }

bool RealBall::above(const RealBall &o) const { return arb_gt(value_, o.value_) != 0; }

bool RealBall::holds_an_integer() const { return arb_contains_int(value_) != 0; }

bool RealBall::finite() const { return arb_is_finite(value_) != 0; }

int RealBall::compare_mids(const RealBall &o) const { return arf_cmp(arb_midref(value_), arb_midref(o.value_)); }

namespace {

// An arf's value as a fraction, exactly; nullopt where it is not finite or its fraction takes more than `mostBits`.
std::optional<Rational> exactly(const arf_t end, std::uint64_t mostBits) {
  if (arf_is_finite(end) == 0) {
    return std::nullopt;
  }
  Integer mantissa;
  Integer exponent;
  arf_get_fmpz_2exp(mantissa.raw(), exponent.raw(), end); // end = mantissa · 2^exponent
  const auto shift = exponent.as_int64_safe_to_negate();
  if (!shift.has_value() || mantissa.bits() + static_cast<std::uint64_t>(*shift < 0 ? -*shift : *shift) > mostBits) {
    return std::nullopt;
  }
  Rational out(mantissa);
  if (*shift >= 0) {
    fmpq_mul_2exp(out.raw(), out.raw(), static_cast<ulong>(*shift));
  } else {
    fmpq_div_2exp(out.raw(), out.raw(), static_cast<ulong>(-*shift));
  }
  return out;
}

// The bits a ball's end is read at: its midpoint's and 64 more, so that an end is the midpoint less or plus the radius
// exactly wherever the radius lies within them, and rounded outward past them (a radius whose exponent lies far below
// the midpoint's would take as many bits as their distance).
slong endBits(const arb_t ball) { return arf_bits(arb_midref(ball)) + 64; }

// An end of a ball (arb_get_lbound_arf and its kind), its value exactly.
template <class End> std::optional<Rational> endOf(End get, const arb_t ball, std::uint64_t mostBits) {
  if (arb_is_finite(ball) == 0) {
    return std::nullopt;
  }
  arf_t end;
  arf_init(end);
  get(end, ball);
  std::optional<Rational> out = exactly(end, mostBits);
  arf_clear(end);
  return out;
}

} // namespace

std::optional<std::pair<Rational, Rational>> RealBall::ends(std::uint64_t mostBits) const {
  const auto lower = endOf([](arf_t e, const arb_t b) { arb_get_lbound_arf(e, b, endBits(b)); }, value_, mostBits);
  const auto upper = endOf([](arf_t e, const arb_t b) { arb_get_ubound_arf(e, b, endBits(b)); }, value_, mostBits);
  if (!lower || !upper) {
    return std::nullopt;
  }
  return std::pair(*lower, *upper);
}

std::optional<Rational> RealBall::least_magnitude(std::uint64_t mostBits) const {
  if (arb_is_finite(value_) != 0 && arb_contains_zero(value_) != 0) {
    return Rational(0);
  }
  RealBall magnitude;
  arb_abs(magnitude.value_, value_); // |midpoint| about the same radius, every point positive here
  return endOf([](arf_t e, const arb_t b) { arb_get_lbound_arf(e, b, endBits(b)); }, magnitude.value_, mostBits);
}

std::optional<Rational> RealBall::greatest_magnitude(std::uint64_t mostBits) const {
  return endOf([](arf_t e, const arb_t b) { arb_get_abs_ubound_arf(e, b, endBits(b)); }, value_, mostBits);
}

bool RealBall::within(long e) const {
  arb_t bound;
  arb_init(bound);
  arb_one(bound);
  arb_mul_2exp_si(bound, bound, e);
  arb_t magnitude;
  arb_init(magnitude);
  arb_abs(magnitude, value_);
  const bool out = arb_le(magnitude, bound) != 0; // every point of |value| at most 2^e
  arb_clear(magnitude);
  arb_clear(bound);
  return out;
}

double RealBall::mid() const { return arf_get_d(arb_midref(value_), ARF_RND_NEAR); }

} // namespace marble::math
