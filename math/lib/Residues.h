#pragma once

// Residues mod m of integer constants too large to write out. A sum is reduced term by term and a power by modular
// exponentiation, so the work grows with an exponent's bits, never its value: 2^(2^100) mod 3 is 1, although
// 2^(2^100) itself can never be built. And residues modulo one fixed prime, each a machine word.

#include <cstdint>
#include <expected>
#include <optional>

#include "Metered.h"
#include "marble/math/Context.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// base^k mod |m|, in [0, |m|), for k >= 0 and m != 0: modular exponentiation, charged to `meter` by the base's
// reduction and k's bits before it is done.
std::expected<Integer, Error> power_residue(const Integer &base, const Integer &k, const Integer &m, Meter &meter);

// Residues modulo the Mersenne prime 2^61 - 1, each one machine word: the values at a point that refute an equality
// (PointValues.h, FactoredProducts.h). An operation on residues costs a constant; reducing a number costs its size and
// is charged to the meter by that size before it is done, so that a number of a million digits costs what its
// division costs, not one word's charge.
inline constexpr std::uint64_t kResiduePrime = (std::uint64_t{1} << 61U) - 1;
// x mod 2^61 - 1, for x below 2^122: two folds of the high bits onto the low.
inline std::uint64_t folded(unsigned __int128 x) {
  std::uint64_t r = static_cast<std::uint64_t>(x & kResiduePrime) + static_cast<std::uint64_t>(x >> 61U);
  r = (r & kResiduePrime) + (r >> 61U);
  return r >= kResiduePrime ? r - kResiduePrime : r;
}
// The ring operations on residues below the prime.
inline std::uint64_t residue_sum(std::uint64_t a, std::uint64_t b) {
  const std::uint64_t s = a + b; // both below 2^61: no overflow
  return s >= kResiduePrime ? s - kResiduePrime : s;
}
inline std::uint64_t residue_difference(std::uint64_t a, std::uint64_t b) {
  return a >= b ? a - b : a + kResiduePrime - b;
}
inline std::uint64_t residue_product(std::uint64_t a, std::uint64_t b) {
  return folded(static_cast<unsigned __int128>(a) * b);
}
// base^exponent by squaring: at most 128 products.
inline std::uint64_t residue_power(std::uint64_t base, std::uint64_t exponent) {
  std::uint64_t out = 1;
  for (; exponent != 0; exponent >>= 1U) {
    if ((exponent & 1U) != 0) {
      out = residue_product(out, base);
    }
    base = residue_product(base, base);
  }
  return out;
}
// The inverse of a residue that is not 0: a^(p - 2) (Fermat's little theorem).
inline std::uint64_t residue_inverse(std::uint64_t a) { return residue_power(a, kResiduePrime - 2); }
// n mod the prime, in [0, p): its division charged to `meter` by n's size before it is done.
std::expected<std::uint64_t, Error> residue(const Integer &n, Meter &meter);
// q mod the prime, the numerator's residue times the inverse of the denominator's; nullopt where the prime divides the
// denominator.
std::expected<std::optional<std::uint64_t>, Error> residue(const Rational &q, Meter &meter);
// base^exponent for a natural exponent of any size: b^e = b^(e mod (p - 1)) for b not 0 (Fermat's little theorem),
// 0^e = 0 for e >= 1 and 0^0 = 1 (the denotation's); the exponent's reduction charged by its size first.
std::expected<std::uint64_t, Error> residue_power(std::uint64_t base, const Integer &exponent, Meter &meter);

// a mod m, m != 0, for a constant past any number: integer coefficients times prime powers whose exponents are natural
// constants (atoms, power_of) and quotients div(x, d) of such constants by a nonzero integer d (whose residue mod m is
// (x mod |d| m - x mod d) / d: div(2^(2^100), 3) mod 5); nullopt for any other a. The remainder has m's sign.
std::expected<std::optional<Integer>, Error> constant_residue(const Context &ctx, PolyId a, const Integer &m,
                                                              Meter &meter);

} // namespace marble::math::detail
