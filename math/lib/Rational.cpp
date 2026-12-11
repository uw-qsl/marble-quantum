#include "marble/math/Rational.h"
#include "marble/math/Sorting.h"

#include "Flint.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>
#include <vector>

#include <gmp.h>
#include <mpfr.h>

namespace marble::math {

Rational::Rational(std::int64_t value) { fmpq_set_si(&value_, value, 1); }

Rational::Rational(const Integer &value) { fmpq_set_fmpz_frac(&value_, value.raw(), Integer(1).raw()); }

std::expected<Rational, Error> Rational::fraction(const Integer &numerator, const Integer &denominator) {
  if (denominator.is_zero()) {
    return fail(ErrorCode::misuse, std::format("the fraction {}/0 has a zero denominator", numerator.text()));
  }
  Rational out;
  fmpq_set_fmpz_frac(out.raw(), numerator.raw(), denominator.raw()); // canonicalises
  return out;
}

std::expected<Rational, Error> Rational::from_text(std::string_view text) {
  const std::size_t slash = text.find('/');
  if (slash == std::string_view::npos) {
    MARBLE_TRY(value, Integer::from_decimal(text));
    return Rational(value);
  }
  MARBLE_TRY(numerator, Integer::from_decimal(text.substr(0, slash)));
  MARBLE_TRY(denominator, Integer::from_decimal(text.substr(slash + 1)));
  return fraction(numerator, denominator);
}

Rational::Rational(const Rational &other) {
  fmpq_init(&value_);
  fmpq_set(&value_, &other.value_);
}

Rational::Rational(Rational &&other) noexcept : value_(other.value_) {
  other.value_.num = 0;
  other.value_.den = 1;
}

Rational &Rational::operator=(const Rational &other) {
  fmpq_set(&value_, &other.value_);
  return *this;
}

Rational &Rational::operator=(Rational &&other) noexcept {
  fmpq_swap(&value_, &other.value_);
  return *this;
}

Rational::~Rational() { fmpq_clear(&value_); }

int Rational::sign() const { return fmpq_sgn(&value_); }

bool Rational::is_integer() const { return fmpz_is_one(&value_.den) != 0; }

Integer Rational::numerator() const {
  Integer out;
  fmpz_set(out.raw(), &value_.num);
  return out;
}

Integer Rational::denominator() const {
  Integer out;
  fmpz_set(out.raw(), &value_.den);
  return out;
}

std::uint64_t Rational::numerator_bits() const { return fmpz_bits(&value_.num); }

std::uint64_t Rational::denominator_bits() const { return fmpz_bits(&value_.den); }

std::string Rational::text() const {
  if (is_integer()) {
    return numerator().text();
  }
  return numerator().text() + "/" + denominator().text();
}

std::optional<Rational> Rational::of_double(double d) {
  if (!std::isfinite(d)) {
    return std::nullopt;
  }
  mpq_t q;
  mpq_init(q);
  mpq_set_d(q, d); // exact: a double is a dyadic rational
  Rational out;
  fmpq_set_mpq(out.raw(), q);
  mpq_clear(q);
  return out;
}

double Rational::to_double() const {
  // below the normal range a double is a multiple of 2^−1074: the nearest one, ties to even, in one rounding (a 53-bit
  // value's mpfr_get_d rounds twice there)
  constexpr int kSubnormal = -std::numeric_limits<double>::min_exponent + std::numeric_limits<double>::digits; // 1074
  const Rational normal = *Rational::fraction(Integer(1), power2(-std::numeric_limits<double>::min_exponent + 1));
  const bool negative = sign() < 0;
  const Rational magnitude = negative ? -*this : *this;
  if (magnitude < normal) {
    const Rational scaled = magnitude * Rational(power2(kSubnormal));
    const Integer down = floor(scaled);
    const Rational rest = scaled - Rational(down);
    const Rational half = *Rational::fraction(Integer(1), Integer(2));
    const bool up = half < rest || (rest == half && fmpz_is_odd(down.raw()) != 0);
    const double out = std::ldexp((up ? down + Integer(1) : down).to_double(), -kSubnormal);
    return negative ? -out : out;
  }
  mpq_t q;
  mpq_init(q);
  fmpq_get_mpq(q, &value_);
  mpfr_t x;
  mpfr_init2(x, std::numeric_limits<double>::digits);
  mpfr_set_q(x, q, MPFR_RNDN);
  const double out = mpfr_get_d(x, MPFR_RNDN);
  mpfr_clear(x);
  mpq_clear(q);
  return out;
}

std::uint64_t Rational::hash() const {
  return detail::hash_fmpz(value_.num) * 0x9E3779B97F4A7C15ULL ^ detail::hash_fmpz(value_.den);
}

Rational &Rational::operator+=(const Rational &other) {
  fmpq_add(&value_, &value_, &other.value_);
  return *this;
}

Rational &Rational::operator-=(const Rational &other) {
  fmpq_sub(&value_, &value_, &other.value_);
  return *this;
}

Rational &Rational::operator*=(const Rational &other) {
  fmpq_mul(&value_, &value_, &other.value_);
  return *this;
}

Rational operator-(const Rational &a) {
  Rational out;
  fmpq_neg(out.raw(), a.raw());
  return out;
}

bool operator==(const Rational &a, const Rational &b) { return fmpq_equal(a.raw(), b.raw()) != 0; }

std::strong_ordering operator<=>(const Rational &a, const Rational &b) { return fmpq_cmp(a.raw(), b.raw()) <=> 0; }

// a^k / b^k is reduced when a / b is: no gcd is run.
std::expected<Rational, Error> pow(const Rational &base, std::uint64_t k, const Budget &budget) {
  Integer num;
  Integer den;
  MARBLE_ASSIGN_OR_RETURN(num, pow(base.numerator(), k, budget));
  MARBLE_ASSIGN_OR_RETURN(den, pow(base.denominator(), k, budget));
  return detail::reduced_fraction(std::move(num), std::move(den));
}

std::expected<Rational, Error> divide(const Rational &a, const Rational &b) {
  if (b.is_zero()) {
    return fail(ErrorCode::misuse, std::format("division of {} by zero", a.text()));
  }
  Rational out;
  fmpq_div(out.raw(), a.raw(), b.raw());
  return out;
}

Integer floor(const Rational &a) {
  Integer out;
  fmpz_fdiv_q(out.raw(), &a.raw()->num, &a.raw()->den);
  return out;
}

Rational abs(const Rational &a) {
  Rational out;
  fmpq_abs(out.raw(), a.raw());
  return out;
}

std::int64_t valuation(const Rational &a, const Integer &p) {
  const auto up = static_cast<std::int64_t>(remove_prime(a.numerator(), p).exponent);
  const auto down = static_cast<std::int64_t>(remove_prime(a.denominator(), p).exponent);
  return up - down;
}

Rational times_prime_power(const Rational &a, const Integer &p, std::int64_t k) {
  Integer scale;
  fmpz_pow_ui(scale.raw(), p.raw(), fmpz_get_ui(abs(Integer(k)).raw())); // |k| of every int64, -2^63's too
  Rational out = a;
  if (k >= 0) {
    fmpq_mul_fmpz(out.raw(), out.raw(), scale.raw());
  } else {
    fmpq_div_fmpz(out.raw(), out.raw(), scale.raw());
  }
  return out;
}

int sign_of_powers_of_two(std::span<const std::pair<Rational, Integer>> terms) {
  // a * 2^e with integers a: the common denominator taken out, a positive factor that keeps the sign
  Integer denominator(1);
  for (const auto &[c, e] : terms) {
    denominator = lcm(denominator, c.denominator());
  }
  std::vector<std::pair<Integer, Integer>> by_exponent; // (e, a), a != 0, highest e first
  Integer magnitude(0);                                 // the sum of |a|: every tail is below 2^(its top + bits)
  for (const auto &[c, e] : terms) {
    if (!c.is_zero()) {
      by_exponent.emplace_back(e, divexact(c.numerator() * denominator, c.denominator()));
      magnitude += abs(by_exponent.back().second);
    }
  }
  marble::sort(by_exponent, [](const auto &x, const auto &y) { return x.first > y.first; });
  const std::uint64_t reach = magnitude.bits();
  Integer sum(0); // the terms so far are sum * 2^top
  Integer top(0);
  for (const auto &[e, a] : by_exponent) {
    if (sum.is_zero()) {
      sum = a;
      top = e;
      continue;
    }
    const std::optional<std::uint64_t> gap = (top - e).as_natural_at_most(reach); // the exponents descend
    if (!gap || *gap >= reach) { // |sum| 2^top >= 2^(e + reach) > the rest, each of its terms |a'| 2^e' with e' <= e
      return sum.sign();
    }
    sum = (sum * power2(*gap)) + a; // gap < reach: a few bits
    top = e;
  }
  return sum.sign();
}

} // namespace marble::math
