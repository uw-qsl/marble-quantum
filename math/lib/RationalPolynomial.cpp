#include "RationalPolynomial.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>
#include <flint/fmpz_poly.h>

#include "Cost.h"
#include "Flint.h"
#include "OpenPoly.h"

namespace marble::math::detail {
namespace {

// Rationals in FLINT's own array, freed on every path out of its scope.
class RationalArray {
public:
  explicit RationalArray(std::span<const Rational> values)
      : length_(static_cast<slong>(values.size())), entries_(_fmpq_vec_init(length_)) {
    for (slong i = 0; i < length_; ++i) {
      fmpq_set(entries_ + i, values[static_cast<std::size_t>(i)].raw());
    }
  }
  RationalArray(const RationalArray &) = delete;
  RationalArray &operator=(const RationalArray &) = delete;
  RationalArray(RationalArray &&) = delete;
  RationalArray &operator=(RationalArray &&) = delete;
  ~RationalArray() { _fmpq_vec_clear(entries_, length_); }
  [[nodiscard]] const fmpq *get() const { return entries_; }

private:
  slong length_;
  fmpq *entries_;
};

// A polynomial's coefficients as integers over one denominator.
struct OverDenominator {
  IntPoly numerators;
  Integer denominator{1};
};

OverDenominator over_denominator(std::span<const Rational> p) {
  OverDenominator out;
  const auto length = static_cast<slong>(p.size());
  const RationalArray entries(p);
  fmpz_poly_fit_length(out.numerators.get(), length);
  _fmpq_vec_get_fmpz_vec_fmpz(out.numerators.get()->coeffs, out.denominator.raw(), entries.get(), length);
  _fmpz_poly_set_length(out.numerators.get(), length);
  _fmpz_poly_normalise(out.numerators.get());
  return out;
}

// The bits of a polynomial's largest numerator, and of its denominators together (their common one's, at most).
struct Sizes {
  std::uint64_t numerator = 0;
  std::uint64_t denominators = 0;
};

Sizes sizes(std::span<const Rational> p) {
  Sizes out;
  for (const Rational &c : p) {
    out.numerator = std::max(out.numerator, c.numerator_bits());
    out.denominators += c.denominator_bits() > 1 ? c.denominator_bits() : 0; // a denominator 1 adds nothing
  }
  return out;
}

Integer coefficient(const IntPoly &p, std::size_t i) {
  Integer out;
  fmpz_poly_get_coeff_fmpz(out.raw(), p.get(), static_cast<slong>(i));
  return out;
}

std::span<const Rational> without_leading_zeros(std::span<const Rational> p) {
  while (!p.empty() && p.back().is_zero()) {
    p = p.first(p.size() - 1);
  }
  return p;
}

// n!'s bits, at most: log2(n!) is below n·⌊log2 n⌋ + 1 (it is about n·(log2 n − 1.44)).
std::uint64_t factorial_bits(std::uint64_t n) { return (n * (static_cast<std::uint64_t>(std::bit_width(n)) - 1)) + 1; }

} // namespace

std::expected<std::vector<Rational>, Error> polynomial_product(std::span<const Rational> a, std::span<const Rational> b,
                                                               Meter &meter) {
  if (a.empty() || b.empty()) {
    return {};
  }
  // Each side brought over its denominator (a product a coefficient), one product of the two integer polynomials, a
  // coefficient packed to both sides' bits, and each coefficient of it reduced with the denominators' product.
  const Sizes sa = sizes(a);
  const Sizes sb = sizes(b);
  const std::uint64_t wa = limbs(sa.numerator + sa.denominators);
  const std::uint64_t wb = limbs(sb.numerator + sb.denominators);
  const std::uint64_t packed = wa + wb + 1;
  const std::uint64_t denominator = limbs(sa.denominators + sb.denominators);
  const SaturatingCount ops =
      (product_ops(wa, limbs(sa.denominators)) * a.size()) + (product_ops(wb, limbs(sb.denominators)) * b.size()) +
      product_ops(SaturatingCount(packed) * a.size(), SaturatingCount(packed) * b.size()) +
      ((product_ops(packed, denominator) + gcd_ops(packed, denominator)) * (a.size() + b.size()));
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a product of polynomials"));
  const OverDenominator x = over_denominator(a);
  const OverDenominator y = over_denominator(b);
  IntPoly product;
  fmpz_poly_mul(product.get(), x.numerators.get(), y.numerators.get());
  const Integer over = x.denominator * y.denominator;
  std::vector<Rational> out(a.size() + b.size() - 1);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = *Rational::fraction(coefficient(product, i), over);
  }
  return out;
}

SaturatingCount polynomial_sum_bits(std::span<const Rational> p, const Integer &lower, const Integer &upper) {
  p = without_leading_zeros(p);
  if (p.empty()) {
    return SaturatingCount(0);
  }
  // |Σ p(x)| ≤ (upper − lower)·Σ_j |p_j|·X^j with X the larger end's size; its numerator, times the denominators.
  const Sizes s = sizes(p);
  const std::uint64_t end = std::max(lower.bits(), upper.bits());
  return (SaturatingCount(end) * (p.size() - 1)) + (upper - lower).bits() + s.numerator + s.denominators +
         static_cast<std::uint64_t>(std::bit_width(p.size()));
}

SaturatingCount polynomial_sum_ops(std::uint64_t terms, std::uint64_t numerator, std::uint64_t denominators,
                                   std::uint64_t end) {
  // The sides: p[j]·j! over p's denominators, and B_i·(d!/i!) over the Bernoulli numbers' (|B_i| is at most i!, so
  // each is at most d!; B_i's denominator is a product of distinct primes at most i + 1, so their common one has
  // fewer bits than 2·terms). A product a coefficient to make each side and each coefficient of F, the product of the
  // sides, a coefficient packed to both sides' bits, F at the two ends, and the value's fraction reduced.
  const std::uint64_t factorial = factorial_bits(terms);
  const std::uint64_t ofP = numerator + denominators + factorial;
  const std::uint64_t ofBernoulli = factorial + (2 * terms);
  const std::uint64_t packed = ofP + ofBernoulli + 64;
  const SaturatingCount value = (SaturatingCount(end) * terms) + packed + factorial;
  const SaturatingCount denominator = SaturatingCount(denominators) + (2 * terms) + (2 * factorial);
  return ((product_ops(limbs(ofP), limbs(factorial)) + product_ops(limbs(ofBernoulli), limbs(factorial)) +
           product_ops(limbs(packed), limbs(factorial))) *
          terms) +
         product_ops(SaturatingCount(limbs(packed)) * terms, SaturatingCount(limbs(packed)) * terms) +
         (evaluation_steps(terms + 1, packed + factorial, end) * (2 * kStepOps)) +
         gcd_ops(limbs(value), limbs(denominator));
}

std::expected<Rational, Error> polynomial_sum(std::span<const Rational> p, const Integer &lower, const Integer &upper,
                                              Meter &meter) {
  p = without_leading_zeros(p);
  if (p.empty()) {
    return Rational(0);
  }
  const std::size_t terms = p.size(); // p's degree + 1
  MARBLE_TRY(bernoulli_numbers, bernoulli(terms, meter));
  const Sizes sp = sizes(p);
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(polynomial_sum_ops(terms, sp.numerator, sp.denominators, std::max(lower.bits(), upper.bits())),
                      "a closed-form sum"));

  // a[d − j] = p[j]·j!, the highest degree first, so that the product's coefficient n is Σ_i a_(d − n + i)·b_i
  std::vector<Rational> reversed(terms);
  Integer rising(1); // j!
  for (std::size_t j = 0; j < terms; ++j) {
    if (j > 1) {
      rising = rising * Integer(static_cast<std::int64_t>(j));
    }
    reversed[terms - 1 - j] = p[j] * Rational(rising);
  }
  // b[i] = B_i·(d!/i!): B_i / i! over d!
  std::vector<Rational> scaled(terms);
  Integer falling(1); // d!/i!, from i = d down
  for (std::size_t i = terms; i-- > 0;) {
    scaled[i] = bernoulli_numbers[i] * Rational(falling);
    falling = falling * Integer(static_cast<std::int64_t>(std::max<std::size_t>(i, 1)));
  }
  const Integer ofDegree = falling; // d!
  const OverDenominator a = over_denominator(reversed);
  const OverDenominator b = over_denominator(scaled);
  IntPoly product;
  fmpz_poly_mullow(product.get(), a.numerators.get(), b.numerators.get(), static_cast<slong>(terms));
  // F(X) = (1/D)·Σ_{k=1}^{d+1} product[d + 1 − k]·((d + 1)!/k!)·X^k, D = (the sides' denominators)·d!·(d + 1)!
  IntPoly sums;
  fmpz_poly_fit_length(sums.get(), static_cast<slong>(terms + 1));
  Integer above(1); // (d + 1)!/k!, from k = d + 1 down
  for (std::size_t k = terms; k >= 1; --k) {
    const Integer c = coefficient(product, terms - k) * above;
    fmpz_poly_set_coeff_fmpz(sums.get(), static_cast<slong>(k), c.raw());
    above = above * Integer(static_cast<std::int64_t>(k));
  }
  const Integer over = a.denominator * b.denominator * ofDegree * above; // above is (d + 1)! here
  Integer high;
  Integer low;
  fmpz_poly_evaluate_fmpz(high.raw(), sums.get(), upper.raw());
  fmpz_poly_evaluate_fmpz(low.raw(), sums.get(), lower.raw());
  return *Rational::fraction(high - low, over);
}

} // namespace marble::math::detail
