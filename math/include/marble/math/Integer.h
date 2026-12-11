#pragma once

// Integer: an element of Z, a value type over FLINT's fmpz, which stores small values inline.

#include <compare>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gmp.h> // before FLINT, which then declares its conversions to and from GMP

#include <flint/fmpz.h>

#include "marble/math/Budget.h"
#include "marble/math/Error.h"

namespace marble::math {

class Integer {
public:
  Integer() = default;
  [[nodiscard]] static Integer from_natural(std::uint64_t value);
  Integer(std::int64_t value); // NOLINT(google-explicit-constructor): the argument is the value (TotW #142)

  // A decimal with an optional minus sign: [-]digits. error.budget_exceeded past budget.number_bits, refused before it
  // is converted when its digits show it.
  static std::expected<Integer, Error> from_decimal(std::string_view text, const Budget &budget = {});
  // Whether a decimal of `significant` significant digits can be within budget.number_bits: refused where its digits
  // show it is not (d digits are more than 3 (d - 1) bits), before any of them is read or copied.
  static std::expected<void, Error> decimal_within_budget(std::size_t significant, const Budget &budget);

  Integer(const Integer &other);
  Integer(Integer &&other) noexcept;
  Integer &operator=(const Integer &other);
  Integer &operator=(Integer &&other) noexcept;
  ~Integer();

  [[nodiscard]] int sign() const;
  [[nodiscard]] bool is_zero() const { return sign() == 0; }
  // The value as a machine integer where that is safe for what is done with it next; nullopt elsewhere.
  // as_int64_safe_to_add: where |value| < 2^62, so that its negation, its absolute value, and the sum or difference
  // of two values it gave are int64 too: an offset, a lane, a shift, an exponent, and its neighbours v - 1 and v + 1.
  [[nodiscard]] std::optional<std::int64_t> as_int64_safe_to_add() const;
  // as_int64_safe_to_negate: where |value| < 2^63, so that its negation and its absolute value are int64 too, and
  // nothing more: a shift negated for its mirror, a table's amount, a stencil's offset whose span is taken exactly.
  [[nodiscard]] std::optional<std::int64_t> as_int64_safe_to_negate() const;
  // as_natural_at_most: where 0 <= value <= most, the most being what the caller's arithmetic is safe for (a budget,
  // a table's size, 2^32 - 1 where two such values are multiplied): a count, a width, an extent, an index, a position
  // or an exponent's magnitude.
  [[nodiscard]] std::optional<std::uint64_t> as_natural_at_most(std::uint64_t most) const;
  [[nodiscard]] std::uint64_t bits() const; // the bit length of |value|; 0 for zero
  [[nodiscard]] std::string text() const;   // decimal, "-" for negatives, "0" for zero
  [[nodiscard]] double to_double() const;   // correctly rounded
  [[nodiscard]] std::uint64_t hash() const;

  Integer &operator+=(const Integer &other);
  Integer &operator-=(const Integer &other);
  Integer &operator*=(const Integer &other);
  // Each returns its operand, moved: `return a += b` would copy the result.
  friend Integer operator+(Integer a, const Integer &b) {
    a += b;
    return a;
  }
  friend Integer operator-(Integer a, const Integer &b) {
    a -= b;
    return a;
  }
  friend Integer operator*(Integer a, const Integer &b) {
    a *= b;
    return a;
  }
  friend Integer operator-(const Integer &a);
  friend bool operator==(const Integer &a, const Integer &b);
  friend std::strong_ordering operator<=>(const Integer &a, const Integer &b);

  // FLINT's representation, for the library's own arithmetic.
  [[nodiscard]] const fmpz *raw() const { return &value_; }
  fmpz *raw() { return &value_; }

private:
  fmpz value_ = 0;
};

Integer abs(const Integer &a);
Integer gcd(const Integer &a, const Integer &b);
Integer lcm(const Integer &a, const Integer &b);
// a / b, where b divides a and b != 0.
Integer divexact(const Integer &a, const Integer &b);
// The q-th root of a natural n where it is an integer, else nullopt (q >= 1); past n's bits only 0 and 1 have one.
std::optional<Integer> exact_root(const Integer &n, const Integer &q);
// b divides a (every b divides 0; 0 divides only 0).
bool divides(const Integer &b, const Integer &a);
// base^exponent, refused when the result would have more than budget.number_bits bits.
std::expected<Integer, Error> pow(const Integer &base, std::uint64_t exponent, const Budget &budget);
// The fewest bits |base|^k can have for |base| >= 2, (bits(base) - 1) k + 1, a count (Budget.h): a power is refused at
// once only when even these pass a bits budget, since the most, k bits(base), would refuse 2^600 at 1,000 bits.
SaturatingCount fewest_power_bits(const Integer &base, std::uint64_t k);
Integer fewest_power_bits(const Integer &base, const Integer &k);
// The most bits |base|^k can have, k bits(base), a count: a constant power is built as a number only where even these
// are within kMostNumberBits (power_of), so that its number never passes them.
SaturatingCount most_power_bits(const Integer &base, SaturatingCount k);
// The exponent of the prime p in a != 0, and a with every factor p removed.
struct Valuation {
  std::uint64_t exponent = 0;
  Integer rest;
};
Valuation remove_prime(const Integer &a, const Integer &p);

// The register sizes and bit patterns of a natural number (ExactExprs' w, tz and popcount):
// w(m) = ⌈log₂ m⌉ for m ≥ 1 (0 for m ≤ 1), the qubits a register of m values takes; tz(k), the trailing zeros of k
// (0 for 0); popcount(k), the ones of |k|; bit(k, i) of k in two's complement; k mod 2^w; and 2^k.
std::uint64_t register_width(const Integer &m);
std::uint64_t trailing_zeros(const Integer &k);
std::uint64_t popcount(const Integer &k);
bool bit(const Integer &k, std::uint64_t i);
Integer modulo_power2(const Integer &k, std::uint64_t w);
Integer power2(std::uint64_t k);
// base^exponent mod |modulus|, in [0, |modulus|), for exponent >= 0 and modulus != 0: by modular exponentiation, two
// products mod |modulus| a bit of the exponent, so its work grows with the exponent's bits and never its value.
Integer power_modulo(const Integer &base, const Integer &exponent, const Integer &modulus);
// |a| as a count (Budget.h): exact below 2^128, saturated past it.
SaturatingCount count_of(const Integer &a);
// A prime and its exponent in a factorization.
struct PrimePower {
  Integer prime;
  std::uint64_t exponent = 0;
};
// The factorization of a >= 2 into primes, ascending, within a bounded effort: trial division by the primes below 2^16,
// one unit of budget.compilation_steps per limb of what remains per prime, until what remains fits 64 bits; FLINT
// factors that at once. Past budget.compilation_steps, error.budget_exceeded; a remainder over 64 bits, error.domain:
// general factoring costs more than any polynomial in the number's size, so the method stops there, by its definition.
// The limb divisions made are added to `*spent` when it is not null.
std::expected<std::vector<PrimePower>, Error> prime_factors(const Integer &a, const Budget &budget,
                                                            std::uint64_t *spent = nullptr);

} // namespace marble::math
