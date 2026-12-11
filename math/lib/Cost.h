#pragma once

// The cost model by which a Meter (Metered.h) charges work, so that a work budget bounds running time whatever the
// numbers' sizes: big-number arithmetic, then each loop's charge per item. Not installed.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>

#include "marble/math/Budget.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// ⌊√n⌋, in integers.
inline std::uint64_t floor_sqrt(std::uint64_t n) {
  std::uint64_t root = 0;
  for (std::uint64_t bit = std::uint64_t{1} << 62U; bit != 0; bit >>= 2U) {
    if (n >= root + bit) {
      n -= root + bit;
      root = (root >> 1U) + bit;
    } else {
      root >>= 1U;
    }
  }
  return root;
}

// The cost of big-number arithmetic, in operations of about half a nanosecond, a step of the meter being 1,024 of them
// (about half a microsecond whatever the numbers). Fitted to FLINT on arm64 from 16 to 2^18 limbs, within 1-3x above;
// below 16 limbs an operation's fixed cost dominates (about 45 ns for a gcd of one limb), which the caller's charge per
// operation covers. A product of numbers of x and y limbs, schoolbook below about 300 limbs and
// near-linear above: min(x y / 2, 6 n log2 n) with n = x + y. A gcd, which reducing a fraction runs: a division of the
// larger by the smaller (2.5 products) and a half-gcd of the smaller, 2 s log2(s)^3 with s = min(x, y).
// Every price is a SaturatingCount (Budget.h), exact below 2^128, so that its minimum and its scalings are exact and a
// saturated one stays past every budget; its limbs too, where they are a size the formula predicts.
using math::kStepOps; // operations in a step of the meter (Budget.h)
inline std::uint64_t limbs(std::uint64_t bits) { return 1 + bits / 64; }
inline SaturatingCount limbs(SaturatingCount bits) { return bits.dividedBy(64) + 1; }
// n · bit_width(n)^power, the log factors of the prices below; past every budget where n is (n is a factor).
inline SaturatingCount times_bit_width(SaturatingCount n, unsigned power) {
  const std::optional<std::uint64_t> log = n.bitWidth();
  if (!log.has_value()) {
    return SaturatingCount::pastAnyBudget();
  }
  SaturatingCount out = n;
  for (unsigned i = 0; i < power; ++i) {
    out = out * *log;
  }
  return out;
}
inline SaturatingCount product_ops(SaturatingCount x, SaturatingCount y) {
  return lesser((x * y).dividedBy(2), times_bit_width(x + y, 1) * 6);
}
inline SaturatingCount product_ops(std::uint64_t x, std::uint64_t y) {
  return product_ops(SaturatingCount(x), SaturatingCount(y));
}
inline SaturatingCount gcd_ops(SaturatingCount x, SaturatingCount y) {
  return (product_ops(x, y) * 5).dividedBy(2) + (times_bit_width(lesser(x, y), 3) * 2);
}
inline SaturatingCount gcd_ops(std::uint64_t x, std::uint64_t y) {
  return gcd_ops(SaturatingCount(x), SaturatingCount(y));
}
// Building a number: allocating, writing and hashing it, about 8 ns a limb at sizes past the caches, 16 operations; an
// output costs at least its size.
inline constexpr std::uint64_t kBuiltLimbOps = 16;
// A term of a sum collected, sorted and interned, beside its coefficient's arithmetic: 16 to 50 ns for sums of up to
// 10^5 terms over one to three variables. Charging it keeps a sum's bookkeeping from running unmetered.
inline constexpr std::uint64_t kSumTermOps = 128;
// The sort of a sum's terms, beside kSumTermOps: about log2 n comparisons a term, each a memoized lookup (about 7 ns)
// and a walk of the factors the two monomials share (1 to 1.2 ns a factor, warm and cold). Shuffled terms cost 3 to 37
// times the per-term charge alone, so the sort is charged separately.
inline constexpr std::uint64_t kCompareOps = 16;
inline constexpr std::uint64_t kFactorCompareOps = 2;
inline SaturatingCount sort_ops(std::uint64_t terms, std::uint64_t factors) {
  const auto log = static_cast<std::uint64_t>(std::bit_width(terms));
  return (SaturatingCount(terms) * log * kCompareOps) + (SaturatingCount(factors) * log * kFactorCompareOps);
}

// A division of an x-limb integer by a y-limb one, exact or a test of divisibility: about twice a product of the
// quotient and the divisor, fitted to FLINT.
inline SaturatingCount division_ops(std::uint64_t x, std::uint64_t y) {
  return product_ops(x >= y ? x - y + 1 : 1, y) * 2;
}
inline SaturatingCount built_ops(const Rational &c) {
  return (SaturatingCount(limbs(c.numerator_bits())) + limbs(c.denominator_bits())) * kBuiltLimbOps;
}
// The arithmetic of coefficients, by their sizes (FLINT's fmpq_add and fmpq_mul): integers add in a pass and multiply;
// fractions add by a gcd of the denominators and three products, and multiply by gcds of each numerator with the
// other's denominator and two products. A result kept is charged as built by its keeper.
inline SaturatingCount sum_ops(const Rational &a, const Rational &b) {
  const std::uint64_t x = limbs(std::max(a.numerator_bits(), a.denominator_bits()));
  const std::uint64_t y = limbs(std::max(b.numerator_bits(), b.denominator_bits()));
  if (a.is_integer() && b.is_integer()) {
    return SaturatingCount(x) + y;
  }
  return gcd_ops(limbs(a.denominator_bits()), limbs(b.denominator_bits())) + (product_ops(x, y) * 3);
}
// A comparison of two rationals (FLINT's fmpq_cmp): integers in a pass over their limbs; fractions by their cross
// products, a's numerator times b's denominator against b's numerator times a's.
inline SaturatingCount compare_ops(const Rational &a, const Rational &b) {
  const std::uint64_t x = limbs(std::max(a.numerator_bits(), a.denominator_bits()));
  const std::uint64_t y = limbs(std::max(b.numerator_bits(), b.denominator_bits()));
  if (a.is_integer() && b.is_integer()) {
    return SaturatingCount(x) + y;
  }
  return product_ops(x, y) * 2;
}
inline SaturatingCount product_ops(const Rational &a, const Rational &b) {
  const std::uint64_t x = limbs(std::max(a.numerator_bits(), a.denominator_bits()));
  const std::uint64_t y = limbs(std::max(b.numerator_bits(), b.denominator_bits()));
  if (a.is_integer() && b.is_integer()) {
    return product_ops(x, y);
  }
  return (gcd_ops(x, y) * 2) + (product_ops(x, y) * 2);
}
// A power of `bits` bits in all, by squaring: the last square's product twice over, and the power built.
inline SaturatingCount power_ops(SaturatingCount bits) {
  const SaturatingCount half = limbs(bits.dividedBy(2));
  return (product_ops(half, half) * 2) + (limbs(bits) * kBuiltLimbOps);
}
inline SaturatingCount power_ops(std::uint64_t bits) { return power_ops(SaturatingCount(bits)); }
// A fraction's power, its numerator's and its denominator's.
inline SaturatingCount power_ops(const Rational &power) {
  return power_ops(power.numerator_bits()) + power_ops(power.denominator_bits());
}
// A power of `base` of `bits` bits: GMP strips a base's factors of 2, so a power of 2 is a shift, built.
inline SaturatingCount power_ops(const Integer &base, SaturatingCount bits) {
  return base == Integer(2) ? limbs(bits) * kBuiltLimbOps : power_ops(bits);
}
inline SaturatingCount power_ops(const Integer &base, std::uint64_t bits) {
  return power_ops(base, SaturatingCount(bits));
}

// ---- The charges of the library's loops, beyond the arithmetic of their numbers (above): one place to recalibrate
// them. In operations, a step being kStepOps, unless named "steps".

// A pair of terms in a product: their monomials merged and the term kept (Product.cpp).
inline constexpr std::uint64_t kTermPairOps = 256;
// An id added to a hash set or found in one: 2 to 11 ns for sets of 10^3 to 10^6 ids (FloorSplit.cpp).
inline constexpr std::uint64_t kIdInsertOps = 16;
// An entry of a vector visited (Vectors.cpp): its node read and its realness answered from a memo or its form, about
// an id's lookup.
inline constexpr std::uint64_t kVectorEntryOps = kIdInsertOps;
// A number of a vector visited (Vectors.cpp's integer and rational products): its zero tested, one word compared for a
// small FLINT number, about half a nanosecond; its arithmetic, where it is not 0, is charged by its size besides.
inline constexpr std::uint64_t kNumberEntryOps = 1;
// A token of a polynomial's text read, beside what the operations it calls charge: its value built and interned (a
// literal, a symbol, a power, a product), and the allocations, unmetered plain values. A token takes about 185 ns on
// large texts, of which the operations it calls charge only about 20 ns (Parse.cpp).
inline constexpr std::uint64_t kTextTokenOps = 384;
// A digit of a literal converted (FLINT's fmpz_set_str): 20 to 25 ns a digit at 5 to 40 million digits, about 51
// operations; a literal is refused past the bits budget before it is converted.
inline constexpr std::uint64_t kDigitOps = 64;
// One factor or exponent term merged into another monomial's (Product.cpp, Powers.cpp).
inline constexpr std::uint64_t kExponentMergeOps = 128;
// A term of a multinomial power: its composition stepped and its monomial looked up (Powers.cpp).
inline constexpr std::uint64_t kMultinomialTermOps = 2 * kStepOps;
// A power's recurrence: a cursor step adds two grades and moves one in a heap, about 0.15 us beside its comparisons;
// a point, about half a step more (Recurrence.cpp).
inline constexpr std::uint64_t kRecurrenceCursorOps = 256;
inline constexpr std::uint64_t kRecurrencePointOps = 512;
// The decider's first pass: a term's variables read, a quarter of a step beside its gcd (Decide.cpp).
inline constexpr std::uint64_t kDecideTermOps = kStepOps / 4;
// An entry of step 5c's elimination updated, a product and a difference of fractions, each reduced: about 60 ns of
// fixed cost at one limb, which a charge for its arithmetic alone would miss (Squares.cpp).
inline constexpr std::uint64_t kRationalUpdateOps = 128;
// A term of the decider's local form copied, compared or added, and found in or added to a map: a fixed cost and a
// few operations a variable (LocalForm.cpp, LocalPoly.cpp).
inline constexpr std::uint64_t kLocalTermOps = 64;
inline constexpr std::uint64_t kLocalVariableOps = 16;
inline SaturatingCount local_term_ops(std::uint64_t vars) {
  return (SaturatingCount(vars) * kLocalVariableOps) + kLocalTermOps;
}
// Step 5's root search: limb operations of a Taylor shift or an evaluation a step, about 8,192 a microsecond on FLINT
// (0.02 to 0.15 ns each from degree 64 to 4,096; Roots.cpp).
inline constexpr std::uint64_t kShiftLimbOpsPerStep = 8'192;
// A Taylor shift p(x + k) of n coefficients of b bits, in steps: n passes over n coefficients, which grow to
// b + n bits(k). One price for the decider's shift (LocalPoly.cpp) and step 5's (Roots.cpp), so both are charged
// alike, in steps rather than raw limb operations.
inline SaturatingCount taylor_shift_steps(std::uint64_t n, std::uint64_t bits, std::uint64_t k_bits) {
  const SaturatingCount width = limbs((SaturatingCount(n) * k_bits) + bits);
  return (SaturatingCount(n) * n * width).dividedBy(kShiftLimbOpsPerStep) + 1;
}
// An evaluation at x of a polynomial of n coefficients of b bits, in steps: n products by x of a value that grows to
// b + n bits(x), each priced as its limbs times x's (Roots.cpp).
inline SaturatingCount evaluation_steps(std::uint64_t n, std::uint64_t bits, std::uint64_t x_bits) {
  const SaturatingCount width = limbs((SaturatingCount(n) * x_bits) + bits);
  return (width * n * limbs(x_bits)).dividedBy(kShiftLimbOpsPerStep) + 1;
}
// Splitting into primes (Arith.cpp): a division by a small prime is a pass of about 3 operations a limb; past 32 bits
// with two primes or more, Pollard-Brent, about 2^16 iterations of 3 ns.
inline constexpr std::uint64_t kSmallPrimeDivisionOps = 3;
inline constexpr std::uint64_t kPollardOps = std::uint64_t{6} << 16U;
// A prime p tested in an n-limb numerator (FLINT's fmpz_remove, Denominator.cpp): the first division by p, about 3n
// operations and two products; then removing p^v, about 2n (8 + 6 log2 v) more.
inline SaturatingCount prime_test_ops(std::uint64_t n, std::uint64_t prime_limbs) {
  return (SaturatingCount(n) * 3) + (product_ops(n, prime_limbs) * 2);
}
inline SaturatingCount prime_removal_ops(std::uint64_t n, std::uint64_t v) {
  return SaturatingCount(n) * 2 * (8 + (6 * static_cast<std::uint64_t>(std::bit_width(v))));
}
// A prime p tried as a perfect power's exponent (PerfectPower.cpp), beside the products its numbers take: a root of a
// word, in operations a bit of p; one of more words, a fixed cost. Calibrated on arm64.
inline constexpr std::uint64_t kWordRootOps = 32;
inline constexpr std::uint64_t kRootFixedOps = 4'096;
// n Bernoulli numbers, in steps: FLINT takes about 1.2 ns n^2 log2 n (OpenPoly.cpp).
inline constexpr std::uint64_t kBernoulliPairsPerStep = 512;
inline SaturatingCount bernoulli_steps(std::uint64_t n) {
  return ((SaturatingCount(n) * n).dividedBy(kBernoulliPairsPerStep) * static_cast<std::uint64_t>(std::bit_width(n))) +
         1;
}
// A row of the exponent lattice reduced by a kept one, in steps: entries a step (Lattice.cpp).
inline constexpr std::uint64_t kLatticeEntriesPerStep = 8;

// The zero summand's kernel (ZeroKernel.cpp), calibrated on arm64 for blocks of n = 4 to 25 on a grid's constraints
// (rows R, free entries P): FLINT's nullspace of the R × P integer matrix is about 0.5 R·P·min(R, P) operations,
// charged four times that.
inline constexpr std::uint64_t kZeroKernelOps = 2;

// Algebraic numbers (ExactAlgebraic.cpp; FLINT's qqbar), calibrated on arm64 with random integer polynomials.
// All the roots of a polynomial of degree d with coefficients of b bits: the factoring over Z and the isolation of the
// roots, 0.3 ms and then about 4 us a d², charged kAlgebraicRootOps · d² · limbs(b + d) beside a fixed cost. A sum or
// product of numbers of degrees d₁, d₂ and heights h₁, h₂ bits: a polynomial of degree D = d₁d₂ at most whose roots
// include the result, then its factoring; about 0.9 us a D² of the result's degree, which is d₁d₂ at most, charged
// kAlgebraicBinaryOps · D² · limbs(d₂h₁ + d₁h₂ + D) beside a fixed cost, about twice the time.
inline constexpr std::uint64_t kAlgebraicFixedOps = 600'000;
inline constexpr std::uint64_t kAlgebraicRootOps = 8'000;
inline constexpr std::uint64_t kAlgebraicBinaryOps = 512;
// A ball evaluation of a polynomial of n terms at `bits` of precision, with its enclosures and comparisons: n products
// of numbers of that size, eight times over.
inline constexpr std::uint64_t kAlgebraicBallOps = 8;
inline SaturatingCount algebraic_ball_ops(std::uint64_t bits, std::uint64_t terms) {
  return product_ops(limbs(bits), limbs(bits)) * terms * kAlgebraicBallOps;
}
// The symbol route's polynomials (CirculantSupremum.cpp): c̃ of L + 1 coefficients of b bits, its autocorrelation's
// L + 1 sums of up to L + 1 products, and L Chebyshev polynomials of degree up to L added in: L³ products of numbers
// of b + L bits at most (the Chebyshev numbers have about L bits, FLINT builds each in L² operations).
inline SaturatingCount symbol_prepare_ops(std::uint64_t span, std::uint64_t bits) {
  const SaturatingCount terms = SaturatingCount(span) + 1;
  return terms * terms * terms * limbs(SaturatingCount(bits) + span);
}
inline SaturatingCount algebraic_roots_ops(SaturatingCount degree, SaturatingCount bits) {
  return (degree * degree * limbs(degree + bits) * kAlgebraicRootOps) + kAlgebraicFixedOps;
}
inline SaturatingCount algebraic_roots_ops(std::uint64_t degree, std::uint64_t bits) {
  return algebraic_roots_ops(SaturatingCount(degree), SaturatingCount(bits));
}
inline SaturatingCount algebraic_binary_ops(SaturatingCount degree_a, SaturatingCount degree_b, std::uint64_t height_a,
                                            std::uint64_t height_b) {
  const SaturatingCount d = degree_a * degree_b;
  const SaturatingCount bits = (degree_b * height_a) + (degree_a * height_b) + d;
  if (!d.exceeds(1)) { // rationals: a few operations on their numbers
    return limbs(bits) * kAlgebraicBinaryOps;
  }
  return (d * d * limbs(bits) * kAlgebraicBinaryOps) + kAlgebraicFixedOps;
}
inline SaturatingCount algebraic_binary_ops(std::uint64_t degree_a, std::uint64_t degree_b, std::uint64_t height_a,
                                            std::uint64_t height_b) {
  return algebraic_binary_ops(SaturatingCount(degree_a), SaturatingCount(degree_b), height_a, height_b);
}

// The steps of a product of two terms of an exact form (a tower's element, a radicals' or a formal expansion's), their
// monomial's lookup, the sum into the result's map and the fractions' gcds (about 2 µs, four steps of half a
// microsecond); `pairs` of them over `limbs`-limb coefficients in operations.
inline constexpr std::uint64_t kPairSteps = 4;
inline SaturatingCount pair_ops(SaturatingCount pairs, SaturatingCount limbs) {
  return pairs * ((product_ops(limbs, limbs) * 3) + (kPairSteps * kStepOps));
}
inline SaturatingCount pair_ops(std::uint64_t pairs, std::uint64_t limbs) {
  return pair_ops(SaturatingCount(pairs), SaturatingCount(limbs));
}

} // namespace marble::math::detail
