// A polynomial's coefficients over their least common denominator (Powers.h).

#include <algorithm>
#include <bit>
#include <map>
#include <set>

#include "Flint.h"
#include "Powers.h"

namespace marble::math::detail {

std::expected<CommonDenominator, Error> CommonDenominator::of(std::span<const Term> terms, std::uint32_t k,
                                                              Meter &meter) {
  Integer denominator(1);
  std::map<Integer, std::uint64_t> primes; // D's, from the denominators', each bounded by the budget
  CommonDenominator out;
  std::set<Integer> split; // the denominators split so far: each once
  for (const Term &term : terms) {
    const Integer d = term.coefficient.denominator();
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(kStepOps + gcd_ops(limbs(denominator.bits()), limbs(d.bits())), "a common denominator"));
    denominator = lcm(denominator, d);
    if (d == Integer(1) || !out.split_ || !split.insert(d).second) {
      continue;
    }
    const std::expected<std::vector<PrimePower>, Error> parts = prime_factors_charged(d, meter, "a common denominator");
    if (!parts.has_value() && meter.exhausted()) {
      return std::unexpected(parts.error());
    }
    out.split_ = parts.has_value();
    for (const PrimePower &part : out.split_ ? *parts : std::span<const PrimePower>()) {
      std::uint64_t &exponent = primes[part.prime];
      exponent = std::max(exponent, part.exponent);
    }
  }
  std::uint64_t widest = 0;
  for (const Term &term : terms) {
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(kStepOps + gcd_ops(limbs(term.coefficient.numerator_bits()), limbs(denominator.bits())),
                        "a common denominator"));
    out.numerators_.push_back((term.coefficient * Rational(denominator)).numerator());
    widest = std::max(widest, out.numerators_.back().bits());
  }
  MARBLE_RETURN_IF_ERROR(power_bits_within(k, widest, terms.size(), meter));
  MARBLE_ASSIGN_OR_RETURN(out.power_, recorded_on(meter, pow(denominator, k, meter.budget())));
  for (const auto &[prime, exponent] : primes) {
    out.primes_.push_back(PrimePower{.prime = prime, .exponent = exponent * k});
  }
  return out;
}

// With D's primes known, the common part of q and D^k is, for each prime p, its power in q up to its power in D^k: a
// division by p (a pass over q) and, when p divides q, its removal. Otherwise one gcd with D^k, a half-gcd of the full
// numbers. (Gcds with D, one at a time, would take as many rounds as q's valuation: about k near c_0^k, when c_0 shares
// a prime with D.)
std::expected<Rational, Error> CommonDenominator::reduce(const Integer &q, Meter &meter) const {
  if (power_ == Integer(1)) {
    return Rational(q);
  }
  if (!split_) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(gcd_ops(limbs(q.bits()), limbs(power_.bits())), "a common denominator"));
    return Rational::fraction(q, power_);
  }
  Integer numerator = q;
  Integer shared(1); // the common part
  for (const PrimePower &part : primes_) {
    // FLINT's fmpz_remove (Cost.h): p tested in q of n limbs, then p^v removed with two divisions by p^v.
    const std::uint64_t n = limbs(numerator.bits());
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(prime_test_ops(n, limbs(part.prime.bits())), "a common denominator"));
    if (fmpz_divisible(numerator.raw(), part.prime.raw()) == 0) {
      continue;
    }
    Valuation found = remove_prime(numerator, part.prime);
    const std::uint64_t common = std::min(found.exponent, part.exponent);
    const SaturatingCount power = limbs(SaturatingCount(found.exponent) * part.prime.bits()); // p^v's limbs
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(prime_removal_ops(n, found.exponent) +
                                               (product_ops(SaturatingCount(n), power) * 2) +
                                               product_ops(SaturatingCount(limbs(shared.bits())), power),
                                           "a common denominator"));
    MARBLE_TRY(part_shared, recorded_on(meter, pow(part.prime, common, meter.budget())));
    shared = shared * part_shared;
    numerator = std::move(found.rest);
    if (found.exponent > common) {
      MARBLE_TRY(excess, recorded_on(meter, pow(part.prime, found.exponent - common, meter.budget())));
      numerator = numerator * excess;
    }
  }
  if (shared == Integer(1)) {
    return reduced_fraction(std::move(numerator), power_);
  }
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(product_ops(limbs(power_.bits()), limbs(shared.bits())), "a common denominator"));
  return reduced_fraction(std::move(numerator), divexact(power_, shared));
}

} // namespace marble::math::detail
