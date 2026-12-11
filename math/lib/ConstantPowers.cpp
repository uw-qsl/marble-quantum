// A literal's powers by its primes: c^e for a literal c >= 1 and any exponent, and b^k for a rational b and a constant
// integer k of any size. This is the one rule wherever a constant's power is built (the reader, the canonical form's
// scalar power, the expansion, range analysis), so a value has one form however it was reached. A constant power is
// the number while its most bits are within kMostNumberBits (past_any_number); past them it is its primes' powers,
// numbers while their most bits together are within the limit and the largest kept as power atoms until the rest
// fits: 6^7000000 is the number 2^7000000 times the atom 3^7000000, and (2/3)^7000000 the number 2^7000000 times the
// atom 3^-7000000, never refused for the exponent's size.

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include "Monomials.h"
#include "Store.h"
#include "marble/math/Faults.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// One prime of a base: the power p^(times · exponent), times negative for a denominator's prime.
struct Part {
  Integer prime;
  std::int64_t times = 0;
};

// The powers kept as powers, no numbers: those at constant exponents, the largest by their most bits (the larger prime
// of a tie: 3^k before 2^k, both 2k bits at most), until the others' together are within kMostNumberBits; a total
// order, so that one value has one form on every platform. A power at another exponent is a symbol anyway (0 bits).
std::vector<bool> kept(const Context &ctx, std::span<const Integer> primes, std::span<const PolyId> exponents) {
  std::vector<SaturatingCount> bits;
  for (std::size_t i = 0; i < primes.size(); ++i) {
    const std::optional<Rational> k = ctx.constant_value(exponents[i]);
    bits.push_back(k.has_value() ? most_power_bits(primes[i], count_of(k->numerator())) : SaturatingCount(0));
  }
  std::vector<std::size_t> largest(primes.size());
  std::ranges::iota(largest, std::size_t{0});
  // the most bits first (more than every count past 2^128, which are alike), then the larger prime
  marble::sort(largest, [&](std::size_t i, std::size_t j) {
    return bits[i].exceeds(bits[j]) || (!bits[j].exceeds(bits[i]) && primes[j] < primes[i]);
  });
  std::vector<bool> out(primes.size(), false);
  const auto rest = [&] { // the most bits of the numbers left
    SaturatingCount sum(0);
    for (std::size_t i = 0; i < bits.size(); ++i) {
      sum = out[i] ? sum : sum + bits[i];
    }
    return sum;
  };
  for (const std::size_t i : largest) {
    if (!rest().exceeds(kMostNumberBits)) {
      break;
    }
    out[i] = true;
  }
  return out;
}

// Π p_i^(e_i), of `sort`: each a number (power_of) or, kept, the power itself.
std::expected<PolyId, Error> powers_of(Context &ctx, std::span<const Integer> primes, std::span<const PolyId> exponents,
                                       Sort sort, Meter &meter) {
  const std::vector<bool> keep = kept(ctx, primes, exponents);
  Rational coefficient(1);
  std::vector<Factor> factors;
  factors.reserve(primes.size());
  for (std::size_t i = 0; i < primes.size(); ++i) {
    if (keep[i]) {
      factors.push_back(power_factor(ctx, Symbol{.kind = SymbolKind::power, .prime = primes[i]}, exponents[i]));
      continue;
    }
    MARBLE_TRY(power, power_of(ctx, primes[i], exponents[i], &meter));
    coefficient *= power.coefficient;
    factors.insert(factors.end(), ctx.factors(power.monomial).begin(), ctx.factors(power.monomial).end());
  }
  sort_canonically(ctx, factors);
  return as_poly(
      ctx, CanonicalMonomial{.coefficient = coefficient, .monomial = intern_monomial(ctx, std::move(factors))}, sort);
}

// Π p^(times · exponent) over `parts`, of `sort` (powers_of).
std::expected<PolyId, Error> parts_power(Context &ctx, const std::vector<Part> &parts, PolyId exponent, Sort sort,
                                         Meter &meter) {
  std::vector<Integer> primes;
  std::vector<PolyId> exponents;
  for (const Part &part : parts) {
    MARBLE_TRY(scaled, scale(ctx, exponent, Rational(part.times), &meter));
    primes.push_back(part.prime);
    exponents.push_back(scaled);
  }
  return powers_of(ctx, primes, exponents, sort, meter);
}

// The parts of a >= 2 (prime_factors), times `sign` · the prime's own exponent, after `into`'s.
std::expected<void, Error> add_parts(const Integer &a, std::int64_t sign, Meter &meter, std::vector<Part> &into) {
  if (a == Integer(1)) {
    return {};
  }
  MARBLE_TRY(primes, prime_factors_charged(a, meter, "a power's base"));
  for (const PrimePower &p : primes) {
    into.push_back(Part{.prime = p.prime, .times = sign * static_cast<std::int64_t>(p.exponent)});
  }
  return {};
}

} // namespace

std::expected<PolyId, Error> prime_powers(Context &ctx, std::span<const std::pair<Integer, Integer>> powers, Sort sort,
                                          Meter &meter) {
  std::vector<Integer> primes;
  std::vector<PolyId> exponents;
  for (const auto &[prime, k] : powers) {
    primes.push_back(prime);
    exponents.push_back(ctx.constant(Rational(k), Sort::index));
  }
  return powers_of(ctx, primes, exponents, sort, meter);
}

bool past_any_number(const Rational &base, const Integer &k) {
  const Integer top = abs(base.numerator());
  if (top <= Integer(1) && base.denominator() == Integer(1)) {
    return false; // 0, 1 and -1 at an exponent of any size: their value
  }
  const std::optional<std::uint64_t> size = abs(k).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!size.has_value()) {
    return true; // an exponent past 64 bits
  }
  const auto bits = [&](const Integer &part) {
    return part == Integer(1) ? SaturatingCount(0) : most_power_bits(part, SaturatingCount(*size));
  };
  return (bits(top) + bits(base.denominator())).exceeds(kMostNumberBits);
}

bool folds_as_constant(const Rational &base, const Integer &k) {
  return (base.is_integer() && abs(base.numerator()) <= Integer(1)) || past_any_number(base, k);
}

std::expected<PolyId, Error> literal_power(Context &ctx, const Integer &base, PolyId exponent, Sort sort,
                                           Meter &meter) {
  const std::optional<Rational> k = ctx.constant_value(exponent);
  if (base == Integer(1) || (k.has_value() && !past_any_number(Rational(base), k->numerator())) ||
      fault_on(Fault::prime_split)) {
    MARBLE_TRY(power, power_of(ctx, base, exponent, &meter)); // a number, or (the fault prime-split) the base as it is
    return as_poly(ctx, power, power.coefficient.is_integer() ? sort : Sort::scalar);
  }
  std::vector<Part> parts;
  MARBLE_RETURN_IF_ERROR(add_parts(base, 1, meter, parts));
  return parts_power(ctx, parts, exponent, sort, meter);
}

std::expected<PolyId, Error> constant_power(Context &ctx, const Rational &base, PolyId exponent, Sort sort,
                                            Meter &meter) {
  const std::optional<Rational> k = ctx.constant_value(exponent);
  if (!k.has_value() || !k->is_integer()) {
    return internal_error("constant_power: an integer exponent");
  }
  const bool odd = !divides(Integer(2), k->numerator());
  if (abs(base.numerator()) <= Integer(1) && base.is_integer()) { // 0, 1 and -1: their value at any exponent
    const Rational value =
        base.is_zero() ? Rational(k->is_zero() ? 1 : 0) : Rational(base.sign() < 0 && odd ? -1 : 1); // 1/0 = 0 below 0
    return ctx.constant(value, sort);
  }
  const Sort of = base.is_integer() && k->sign() >= 0 ? sort : Sort::scalar; // a Laurent power below 0
  PolyId out;
  if (!past_any_number(base, k->numerator())) {
    MARBLE_TRY(top, laurent_power(abs(base.numerator()), k->numerator(), meter));
    MARBLE_TRY(below, laurent_power(base.denominator(), -k->numerator(), meter));
    out = ctx.constant(top * below, of);
  } else {
    std::vector<Part> parts; // the numerator's and the denominator's together, so that the numbers' product fits
    MARBLE_RETURN_IF_ERROR(add_parts(abs(base.numerator()), 1, meter, parts));
    MARBLE_RETURN_IF_ERROR(add_parts(base.denominator(), -1, meter, parts));
    MARBLE_ASSIGN_OR_RETURN(out, parts_power(ctx, parts, exponent, of, meter));
  }
  return base.sign() < 0 && odd ? scale(ctx, out, Rational(-1), &meter) : out; // (-1)^k for an odd k
}

} // namespace marble::math::detail
