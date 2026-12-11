#pragma once

// Rational: an element of Q over FLINT's fmpq, always reduced, with a positive denominator.

#include <compare>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <gmp.h> // before FLINT, which then declares its conversions to and from GMP

#include <flint/fmpq.h>

#include "marble/math/Error.h"
#include "marble/math/Integer.h"

namespace marble::math {

class Rational {
public:
  Rational() = default;
  Rational(std::int64_t value);   // NOLINT(google-explicit-constructor): the argument is the value (TotW #142)
  Rational(const Integer &value); // NOLINT(google-explicit-constructor): an integer is a rational

  // numerator / denominator, reduced; error.misuse for a zero denominator.
  static std::expected<Rational, Error> fraction(const Integer &numerator, const Integer &denominator);
  // "p" or "p/q", each a decimal; the result is reduced.
  static std::expected<Rational, Error> from_text(std::string_view text);

  Rational(const Rational &other);
  Rational(Rational &&other) noexcept;
  Rational &operator=(const Rational &other);
  Rational &operator=(Rational &&other) noexcept;
  ~Rational();

  [[nodiscard]] int sign() const;
  [[nodiscard]] bool is_zero() const { return sign() == 0; }
  [[nodiscard]] bool is_integer() const;
  [[nodiscard]] Integer numerator() const;
  [[nodiscard]] Integer denominator() const;
  [[nodiscard]] std::uint64_t numerator_bits() const; // of |numerator|, without copying it
  [[nodiscard]] std::uint64_t denominator_bits() const;
  [[nodiscard]] std::string text() const; // "p" or "p/q" with q >= 2
  [[nodiscard]] double to_double() const; // correctly rounded
  // A double's exact value; nullopt for an infinity or a NaN.
  [[nodiscard]] static std::optional<Rational> of_double(double d);
  [[nodiscard]] std::uint64_t hash() const;

  Rational &operator+=(const Rational &other);
  Rational &operator-=(const Rational &other);
  Rational &operator*=(const Rational &other);
  // Each returns its operand, moved: `return a += b` would copy the result.
  friend Rational operator+(Rational a, const Rational &b) {
    a += b;
    return a;
  }
  friend Rational operator-(Rational a, const Rational &b) {
    a -= b;
    return a;
  }
  friend Rational operator*(Rational a, const Rational &b) {
    a *= b;
    return a;
  }
  friend Rational operator-(const Rational &a);
  friend bool operator==(const Rational &a, const Rational &b);
  friend std::strong_ordering operator<=>(const Rational &a, const Rational &b);

  [[nodiscard]] const fmpq *raw() const { return &value_; }
  fmpq *raw() { return &value_; }

private:
  fmpq value_ = {.num = 0, .den = 1};
};

// a / b; error.misuse when b is zero.
std::expected<Rational, Error> divide(const Rational &a, const Rational &b);
// base^k, refused when its numerator or denominator would have more than budget.number_bits bits.
std::expected<Rational, Error> pow(const Rational &base, std::uint64_t k, const Budget &budget);
// The floor of a rational.
Integer floor(const Rational &a);
// |a|.
Rational abs(const Rational &a);
// The exponent of the prime p in a != 0: positive in the numerator, negative in the denominator.
std::int64_t valuation(const Rational &a, const Integer &p);
// a * p^k for an integer k of either sign.
Rational times_prime_power(const Rational &a, const Integer &p, std::int64_t k);
// The sign (-1, 0 or 1) of the sum of c * 2^e over `terms`, for rationals c and integers e of any size, decided exactly
// with no 2^e built: the work is polynomial in the terms' count and their coefficients' bits, never in an exponent's
// value, so that a sum such as 3 * 2^(2^100) - 2^(2^100 + 1) - 5 is signed as easily as 3 * 2^4 - 2^5 - 5. The terms,
// highest exponent first, merge into one integer while their exponents are near (each gap below the bits of all the
// coefficients); past such a gap, the sum so far decides the sign alone, the rest being smaller.
int sign_of_powers_of_two(std::span<const std::pair<Rational, Integer>> terms);

} // namespace marble::math
