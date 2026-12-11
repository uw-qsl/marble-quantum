// Whether a sum of terms over integer atoms is an integer at every integer value of its atoms (IntegerTerms.h),
// decided modulo each prime power of the coefficients' common denominator: the terms are reduced there and run through
// the exact tests (IntegerValued.cpp).

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "IntegerTerms.h"
#include "Metered.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// Whether D·f, f the sum of terms, is 0 mod p^a for one prime power p^a of D: by the Chinese remainder theorem, D·f is
// 0 mod D exactly when it is mod each. x^e mod p^a is x^e' for e, e' >= a in one class mod λ(p^a), the exponent of the
// units mod p^a (a multiple of p is then 0, a unit's power periodic), so an exponent is reduced below a + λ. For a = 1
// that is below p, where a polynomial is 0 at every point mod p exactly when each coefficient is (each atom's degree
// below p); otherwise the two exact tests run on the reduced terms, with numbers of p^a's size. Those tests cost work
// in the exponents' values, not their digits, so reducing the exponents keeps the work small.
std::expected<bool, Error> modulo(std::span<const IntegerTerm> terms, const Shape &shape, const PrimePower &part,
                                  Meter &meter) {
  const std::uint64_t a = part.exponent;
  // λ(p^a): p^(a - 1) (p - 1), and 2^(a - 2) for p = 2 past a = 2.
  MARBLE_TRY(below, pow_charged(part.prime, a - 1, meter));
  const Integer m = below * part.prime;
  const Integer lambda =
      part.prime == Integer(2) && a > 2 ? divexact(below, Integer(2)) : below * (part.prime - Integer(1));
  // a monomial's exponents are uint32, so a period past them reduces none, and a + period stays within 64 bits
  const std::optional<std::uint64_t> period = lambda.as_natural_at_most(std::numeric_limits<std::uint32_t>::max());
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(terms.size()) * shape.product, "deciding an integer"));
  ankerl::unordered_dense::map<std::vector<std::pair<std::uint32_t, std::uint32_t>>, Integer, KeyHash>
      reduced; // D c mod m, by reduced monomial
  for (const IntegerTerm &term : terms) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    Integer n = term.coefficient.numerator() * divexact(shape.denominator, term.coefficient.denominator());
    fmpz_mod(n.raw(), n.raw(), m.raw());
    if (n.is_zero()) {
      continue;
    }
    std::vector<std::pair<std::uint32_t, std::uint32_t>> monomial = term.unknowns;
    for (auto &[unknown, exponent] : monomial) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      if (period.has_value() && exponent >= a + *period) {
        exponent = static_cast<std::uint32_t>(a + (exponent - a) % *period);
      }
    }
    marble::sort(monomial);
    Integer &sum = reduced[std::move(monomial)];
    sum += n;
    fmpz_mod(sum.raw(), sum.raw(), m.raw());
  }
  if (a == 1) {
    return std::ranges::all_of(reduced, [](const auto &entry) { return entry.second.is_zero(); });
  }
  std::vector<IntegerTerm> mod;
  for (auto &[monomial, n] : reduced) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    if (!n.is_zero()) {
      mod.push_back(IntegerTerm{.coefficient = *Rational::fraction(n, m), .unknowns = monomial});
    }
  }
  return mod.empty() ? std::expected<bool, Error>(true) : exactly(mod, shape_of(mod), meter);
}

} // namespace

std::expected<bool, Error> integer_valued(std::span<const IntegerTerm> terms, Meter &meter) {
  const Shape shape = shape_of(terms);
  if (shape.denominator == Integer(1)) {
    return true;
  }
  std::expected<std::vector<PrimePower>, Error> primes =
      prime_factors_charged(shape.denominator, meter, "deciding an integer");
  if (!primes.has_value() && primes.error().code != ErrorCode::domain) {
    return std::unexpected(primes.error());
  }
  if (!primes.has_value()) { // a factor past the factoring's limit: test with D whole
    return exactly(terms, shape, meter);
  }
  for (const PrimePower &part : *primes) {
    MARBLE_TRY(valued, modulo(terms, shape, part, meter));
    if (!valued) {
      return false;
    }
  }
  return true;
}

} // namespace marble::math::detail
