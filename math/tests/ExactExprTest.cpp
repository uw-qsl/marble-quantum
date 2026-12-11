// Exact expressions (ExactExpr.h): folding as they are built, values at a target size, text, and growth.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <format>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <set>
#include <string>

#include <gtest/gtest.h>

#include "marble/math/ExactValueQueries.h"

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"
#include "marble/math/RepeatedPhase.h"

namespace marble::math {
namespace {

using testing::read;
using testing::value_or_fail;

class ExactExprTest : public ::testing::Test {
protected:
  XId size(std::string_view text) { return exprs.size(read(ctx, text, Sort::index)); }
  XId n(std::int64_t v) { return exprs.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return exprs.number(*Rational::fraction(Integer(p), Integer(r))); }
  Integer count(XId c, std::int64_t at_n, std::int64_t at_N = 1) {
    Names names;
    names.params.emplace("n", Integer(at_n));
    names.params.emplace("N", Integer(at_N));
    return value_or_fail(exprs.count(c, names));
  }

  void SetUp() override { exprs.declare_size_params({"N", "p"}); } // n log-scale, N and p sizes

  Context ctx;
  Formulas formulas;
  ExactExprs exprs{ctx, formulas};
  const std::set<std::string, std::less<>> logParams{"n"};
};

TEST_F(ExactExprTest, RepeatedPhaseBoundsTheModularProduct) {
  const auto number = [&](const Integer &value) { return exprs.number(Rational(value)); };
  for (const Integer &denominator : {Integer(3), Integer(5), Integer(7), Integer(11), power2(97)}) {
    const auto period = Integer(2) * denominator;
    std::uint64_t previous = 1;
    for (const auto bits : {32U, 64U, 128U, 256U, 512U, 1024U, 2048U}) {
      const auto magnitude = power2(bits);
      std::uint64_t work = 0;
      for (const int numeratorSign : {-1, 0, 1}) {
        for (const int copiesSign : {-1, 0, 1}) {
          const auto numerator = Integer(numeratorSign) * (magnitude + Integer(1));
          const auto copies = Integer(copiesSign) * (power2(bits + 3) + Integer(3));
          const auto angle = exprs.mul(exprs.pi(), exprs.quotient(number(numerator), number(denominator)));
          const auto trips = number(copies);
          const auto first = exprs.size();
          ctx.settle_work();
          const auto start = ctx.work_spent();
          const auto result = repeat_phase(exprs, angle, trips);
          ctx.settle_work();
          work += ctx.work_spent() - start;

          // Direct exact integer multiplication and Euclidean remainder, independent of the expression arena.
          const auto product = numerator * copies;
          Integer residue;
          fmpz_mod(residue.raw(), product.raw(), period.raw());
          EXPECT_EQ(exprs.multiple_of_pi(result.angle), Rational::fraction(residue, denominator));
          EXPECT_EQ(result.present, n(!residue.is_zero()));
          if (product.bits() > 2 * period.bits()) {
            for (auto node = first; node < exprs.size(); ++node) {
              EXPECT_NE(exprs.rational(XId{static_cast<std::uint32_t>(node)}), Rational(product));
            }
          }
        }
      }
      if (bits >= 512)
        EXPECT_LE(work, 4 * std::max<std::uint64_t>(previous, 1));
      previous = work;
    }
  }
}

TEST_F(ExactExprTest, RepeatedPhaseKeepsSharedCopyExpressionsCompact) {
  const auto angle = exprs.mul(q(-5, 7), exprs.pi());
  const auto parameter = size("N");
  const auto initial = power2(100);
  const Names names{.params = {{"N", initial}}};
  const Integer period(14);
  auto copies = parameter;
  int previousDepth = 0;
  std::uint64_t previousWork = 1;
  for (const int depth : {8, 16, 32, 64, 128, 256}) {
    for (int step = previousDepth; step < depth; ++step)
      copies = exprs.max(copies, exprs.add(copies, n(1)));

    ctx.settle_work();
    const auto start = ctx.work_spent();
    const auto phase = repeat_phase(exprs, angle, copies);
    ASSERT_TRUE(phase.present);
    const auto bound = value_or_fail(exprs.at(phase.angle, names));
    const auto presence = value_or_fail(exprs.count(*phase.present, names));
    ctx.settle_work();
    const auto work = ctx.work_spent() - start;
    if (depth >= 64)
      EXPECT_LE(work, 4 * previousWork);
    previousDepth = depth;
    previousWork = work;

    const auto product = Integer(-5) * (initial + Integer(depth));
    Integer residue;
    fmpz_mod(residue.raw(), product.raw(), period.raw());
    EXPECT_EQ(exprs.multiple_of_pi(bound), Rational::fraction(residue, Integer(7)));
    EXPECT_EQ(presence, Integer(!residue.is_zero()));
  }
}

// A point for each value of an index (a circuit step read at each code of a register): its values are right and at()
// holds nothing for it afterwards, so k values of an index hold no k copies of the names. A point of the size's own
// parameters is held once, however often it is read.
TEST_F(ExactExprTest, APassingPointIsReadRightAndNotKept) {
  const XId value = exprs.add(exprs.mul(size("k"), size("N")), exprs.sqrt(size("k")));
  const std::size_t before = exprs.pointsKept();
  for (std::int64_t k = 0; k < 500; ++k) {
    Names names{.params = {{"N", Integer(3)}, {"k", Integer(k * k)}}};
    names.passing = true;
    EXPECT_EQ(value_or_fail(exprs.at(value, names)), n(3 * k * k + k));
  }
  EXPECT_EQ(exprs.pointsKept(), before);
  for (int again = 0; again < 3; ++again) {
    const Names names{.params = {{"N", Integer(3)}, {"k", Integer(49)}}};
    EXPECT_EQ(value_or_fail(exprs.at(value, names)), n(3 * 49 + 7));
  }
  EXPECT_EQ(exprs.pointsKept(), before + 1);
  // Two values read at one passing point share what the caller keeps for its visit: the second costs no more than
  // the first, and nothing of it stays in this object.
  const XId other = exprs.mul(n(2), value);
  Names point{.params = {{"N", Integer(5)}, {"k", Integer(81)}}};
  point.passing = true;
  PointValues visit;
  EXPECT_EQ(value_or_fail(exprs.at(value, point, Powers::numbers, &visit)), n(5 * 81 + 9));
  EXPECT_FALSE(visit.empty());
  EXPECT_EQ(value_or_fail(exprs.at(other, point, Powers::numbers, &visit)), n(std::int64_t{2} * (5 * 81 + 9)));
  EXPECT_EQ(exprs.pointsKept(), before + 1);
}

TEST_F(ExactExprTest, RepeatedPhaseMatchesDirectProductsAndHugeResidues) {
  const auto copies = size("N");
  for (const auto numerator : {-5, -1, 0, 1, 5}) {
    const auto angle = exprs.mul(q(numerator, 3), exprs.pi());
    const auto repeated = repeat_phase(exprs, angle, copies);
    ASSERT_TRUE(repeated.present);
    for (const auto trips : {0, 1, 2, 3, 6, 7, 11}) {
      const auto direct = std::pow(std::polar(1.0, std::numbers::pi * numerator / 3.0), trips);
      const Names names{.params = {{"N", Integer(trips)}}};
      const auto bound = value_or_fail(exprs.at(repeated.angle, names));
      const auto residue = exprs.multiple_of_pi(bound);
      ASSERT_TRUE(residue);
      const double oracle = static_cast<double>(((trips * numerator) % 6 + 6) % 6) / 3.0;
      EXPECT_EQ(*residue, *Rational::fraction(Integer(((trips * numerator) % 6 + 6) % 6), Integer(3)));
      EXPECT_NEAR(std::abs(std::polar(1.0, std::numbers::pi * oracle) - direct), 0.0, 1e-12);
      EXPECT_EQ(value_or_fail(exprs.count(*repeated.present, names)), Integer(oracle != 0));
    }
  }

  const auto repeated = repeat_phase(exprs, exprs.mul(q(-5, 3), exprs.pi()), copies);
  ASSERT_TRUE(repeated.present);
  std::uint64_t previous = 0;
  for (const auto exponent : {5U, 10U, 20U, 40U, 80U, 100U}) {
    const Names names{.params = {{"N", power2(exponent)}}};
    ctx.settle_work();
    const auto before = ctx.work_spent();
    const auto bound = value_or_fail(exprs.at(repeated.angle, names));
    const auto residue = exprs.multiple_of_pi(bound);
    ASSERT_TRUE(residue);
    EXPECT_EQ(*residue, *Rational::fraction(Integer(exponent % 2 == 0 ? 4 : 2), Integer(3)));
    EXPECT_EQ(value_or_fail(exprs.count(*repeated.present, names)), Integer(1));
    ctx.settle_work();
    const auto work = ctx.work_spent() - before;
    if (exponent >= 40) {
      EXPECT_LE(work, 4 * previous);
    }
    previous = work;
  }
}

TEST_F(ExactExprTest, RealPhasePresenceIsProvedOrLeftOpen) {
  const auto one = n(1);
  const auto two = n(2);
  const auto realAngle = exprs.mul(exprs.pi(), exprs.sqrt(two));
  for (const auto angle : {one, exprs.neg(one), realAngle, exprs.neg(realAngle)}) {
    EXPECT_EQ(repeat_phase(exprs, angle, n(0)).present, n(0));
    EXPECT_EQ(repeat_phase(exprs, angle, one).present, one);
    EXPECT_EQ(repeat_phase(exprs, angle, two).present, one);
    EXPECT_EQ(repeat_phase(exprs, angle, exprs.number(Rational(power2(100)))).present, one);
  }
  const auto symbolic = exprs.sub(size("N"), two);
  EXPECT_FALSE(phase_is_nonidentity(exprs, symbolic));
  EXPECT_EQ(repeat_phase(exprs, symbolic, n(0)).present, n(0));
  const auto repeated = repeat_phase(exprs, symbolic, two);
  EXPECT_FALSE(repeated.present);
  for (const auto value : {1, 2, 3}) {
    const Names names{.params = {{"N", Integer(value)}}};
    const auto angle = value_or_fail(exprs.at(repeated.angle, names));
    EXPECT_EQ(phase_is_nonidentity(exprs, angle), n(value != 2));
  }
}

TEST_F(ExactExprTest, IntegerMultiplesOfSymbolicRationalTurnsUseDivisibility) {
  const auto makeAngle = [&](std::string_view unit) {
    return exprs.arg(exprs.scalar(value_or_fail(parse_formula(formulas, unit))));
  };
  for (const auto denominator : {"N - 2", "2 * N + 1"}) {
    const auto angle = makeAngle(std::string("phase(3 - N, ") + denominator + ")");
    for (const int copies : {0, 1, 2, 5, 9}) {
      const auto repeated = repeat_phase(exprs, angle, n(copies));
      ASSERT_TRUE(repeated.present);
      for (const int value : {1, 2, 3, 4, 5, 12}) {
        const auto divisor = std::string_view(denominator) == "N - 2" ? value - 2 : 2 * value + 1;
        const bool present = divisor != 0 && (copies * (3 - value)) % divisor != 0;
        const Names names{.params = {{"N", Integer(value)}}};
        EXPECT_EQ(exprs.count(*repeated.present, names), Integer(present));
      }
    }
  }

  const auto repeated = repeat_phase(exprs, makeAngle("phase(3, N)"), size("p"));
  ASSERT_TRUE(repeated.present);
  std::uint64_t previous = 0;
  for (const auto exponent : {20U, 40U, 80U, 100U}) {
    ctx.settle_work();
    const auto before = ctx.work_spent();
    const auto large = power2(exponent);
    const Names names{.params = {{"N", large}, {"p", large + Integer(1)}}};
    EXPECT_EQ(exprs.count(*repeated.present, names), Integer(1));
    const Names identity{.params = {{"N", large}, {"p", large}}};
    EXPECT_EQ(exprs.count(*repeated.present, identity), Integer(0));
    ctx.settle_work();
    const auto work = ctx.work_spent() - before;
    if (exponent >= 80) {
      EXPECT_LE(work, 4 * previous);
    }
    previous = work;
  }
}

// A parameter neither log-scale nor declared a size proves no growth: it may be log-scale though the host does not
// prove it (Range (2^p − 1), α = p: not superpolylog). Declared, it is a size.
TEST(ExactGrowthScales, AParameterGrowsLikeASizeOnlyWhereDeclaredOne) {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const std::set<std::string, std::less<>> logs{"n"};
  const XId p = x.size(read(ctx, "p", Sort::index));
  const XId nP = x.size(read(ctx, "n * p", Sort::index));
  const XId twoP = x.size(read(ctx, "2^p", Sort::index));
  for (const XId c : {p, nP, x.sqrt(p)}) {
    EXPECT_NE(x.growth(c, logs), Growth::superpolylog) << x.text(c);
  }
  // 2^p is superpolylog whatever p's scale: an exponent is a polynomial in the parameters, so log N is at most
  // a polynomial in p along p, and 2^p at least 2^((log N)^ε)
  EXPECT_EQ(x.growth(twoP, logs), Growth::superpolylog);
  EXPECT_EQ(x.growth(x.size(read(ctx, "n", Sort::index)), logs), Growth::polylog);
  x.declare_size_params({"p"});
  for (const XId c : {p, nP, x.sqrt(p), twoP}) {
    EXPECT_EQ(x.growth(c, logs), Growth::superpolylog) << x.text(c);
  }
}

// A polynomial in one size whose leading term is positive grows as its degree, its other terms' signs whatever: N² −
// 2·N + 2 (a diagonal's last entry, its σ₁'s lower bound). Not so for a negative
// leading term, two parameters, or a log-scale one.
TEST(ExactGrowthScales, APolynomialWithAPositiveLeadingTermGrows) {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  x.declare_size_params({"N", "M"});
  const std::set<std::string, std::less<>> logs{"n"};
  for (const char *grows : {"N * N - 2 * N + 2", "N * N * N - 5 * N * N", "2 * N - 7", "N * N - 3"}) {
    EXPECT_EQ(x.growth(x.size(read(ctx, grows, Sort::index)), logs), Growth::superpolylog) << grows;
  }
  for (const char *other : {"N - N * N + 4", "N * N - M * M", "n * n - 2 * n", "N * M - N"}) {
    EXPECT_NE(x.growth(x.size(read(ctx, other, Sort::index)), logs), Growth::superpolylog) << other;
  }
}

// A value real by its operation is its own conjugate: a size (an index polynomial), a max of real values, a found
// modulus, and the integer counts (a width, trailing zeros, one bits, a mod, [e ≥ 1], a rotation's T or R count). So
// conj(N) − 1 reads as N − 1, whose limits and growth are a polynomial's.
TEST_F(ExactExprTest, AValueRealByItsOperationIsItsOwnConjugate) {
  const XId bigN = size("N");
  const XId angle = exprs.quotient(exprs.pi(), bigN);
  for (const XId real : {bigN, size("N^2 - 3 * N + 1"), exprs.max(bigN, size("2 * N - 3")), exprs.found(0),
                         exprs.width(bigN), exprs.tz(bigN), exprs.popcount(bigN), exprs.mod(bigN, n(3)),
                         exprs.positive(size("N - 2")), exprs.tcount(angle), exprs.rcount(angle)}) {
    EXPECT_EQ(exprs.conj(real), real) << exprs.text(real);
  }
  EXPECT_EQ(exprs.conj(exprs.sub(exprs.mul(n(2), bigN), n(2))), exprs.sub(exprs.mul(n(2), bigN), n(2)));
  const XId z = exprs.add(bigN, exprs.imag()); // N + i: conj stays a conjugate, N − i
  EXPECT_EQ(exprs.conj(z), exprs.sub(bigN, exprs.imag()));
}

TEST_F(ExactExprTest, RationalsFoldAsTheyAreBuilt) {
  EXPECT_EQ(exprs.add(n(2), n(3)), n(5));
  EXPECT_EQ(exprs.mul(n(2), exprs.mul(n(3), n(4))), n(24));
  EXPECT_EQ(exprs.mul(n(0), size("N")), n(0));
  EXPECT_EQ(exprs.add(n(0), size("N")), size("N"));
  EXPECT_EQ(exprs.mul(n(1), size("N")), size("N"));
  EXPECT_EQ(exprs.max(size("N"), size("N")), size("N"));
  // an open item that another is at least at every point, by the sign of their difference
  EXPECT_EQ(exprs.max(size("N"), size("N + 1")), size("N + 1"));
  EXPECT_EQ(exprs.max(size("2 * N + 2"), size("2 * N")), size("2 * N + 2"));
  {
    const XId log3 = exprs.log(n(3));
    const XId first = exprs.mul(size("N"), log3);
    const XId second = exprs.mul(size("N + 1"), log3);
    EXPECT_EQ(exprs.max(first, second), second);
    EXPECT_EQ(exprs.max(second, first), second);
    const XId third = exprs.mul(size("N + 2"), log3);
    const std::vector<XId> three{first, third, second};
    EXPECT_EQ(exprs.max(three), third);
  }
  // a logarithm from 1 on and a root are at least 0, an exponential from 0 on at least 1, by their forms
  EXPECT_EQ(exprs.max(n(0), exprs.log(size("N + 1"))), exprs.log(size("N + 1")));
  EXPECT_EQ(exprs.max(n(0), exprs.sqrt(size("N"))), exprs.sqrt(size("N")));
  EXPECT_EQ(exprs.max(n(1), exprs.exp(size("N"))), exprs.exp(size("N")));
  EXPECT_EQ(exprs.max(exprs.mul(size("N"), exprs.pi()), exprs.mul(size("N + 2"), exprs.pi())),
            exprs.mul(size("N + 2"), exprs.pi()));
  // nor of items that are not real: N + i and N + 1 + i differ by 1, and a maximum is of real values
  {
    const XId first = exprs.add(size("N"), exprs.imag());
    const XId second = exprs.add(size("N + 1"), exprs.imag());
    EXPECT_EQ(exprs.node(exprs.max(first, second)).op, XOp::max);
  }
  // not where the difference changes sign on the domain, or is not decided by its form
  EXPECT_EQ(exprs.node(exprs.max(size("N"), size("2 * N - 3"))).op, XOp::max);
  EXPECT_EQ(exprs.node(exprs.max(size("N"), size("M"))).op, XOp::max);
  {
    const XId below = exprs.log(q(1, 3)); // below 0: of two multiples of it, the lesser multiple is the greater
    const XId first = exprs.mul(size("N"), below);
    EXPECT_EQ(exprs.max(first, exprs.mul(size("N + 1"), below)), first);
    const XId unsigned_ = exprs.cos(n(2)); // a sign its form does not say
    EXPECT_EQ(exprs.node(exprs.max(exprs.mul(size("N"), unsigned_), exprs.mul(size("N + 1"), unsigned_))).op, XOp::max);
  }
  EXPECT_EQ(exprs.max(n(2), n(7)), n(7));
  EXPECT_EQ(size("3"), n(3)); // a constant size is a number
  EXPECT_EQ(exprs.add(size("N"), n(1)), exprs.add(n(1), size("N")));
  EXPECT_EQ(exprs.sqrt(q(9, 4)), q(3, 2));
  EXPECT_EQ(exprs.pow(q(1, 2), n(-3)), n(8));
  EXPECT_EQ(exprs.mul(exprs.imag(), exprs.imag()), n(-1));
  EXPECT_EQ(exprs.acos(n(-1)), exprs.pi());
}

// Numbers that fold to the unit (1 in a product, 0 in a sum) are no item: the other item comes back as it is and no
// node is made, whether it is a sum (which a product with any other number distributes over: c·(a + b) is c·a + c·b),
// a shared sum, a product, a power or a size, and whether the unit is written once, several times or as numbers whose
// product is 1. A product with 1 made the node 1·(a + b) on the way to the sum it gave back.
TEST_F(ExactExprTest, AFoldedUnitIsNoItem) {
  const XId sum = exprs.add(size("N"), n(3));
  const XId shared = exprs.butterfly(size("N"), size("p"), false);
  const XId product = exprs.mul(n(3), size("N"));
  const XId power = exprs.pow(exprs.add(size("N"), n(1)), n(3));
  const XId one = n(1);
  const XId zero = n(0);
  const XId half = q(1, 2);
  const XId two = n(2);
  for (const XId b : {sum, shared, product, power, size("N")}) {
    const std::size_t before = exprs.size();
    EXPECT_EQ(exprs.mul(one, b), b) << exprs.text(b);
    EXPECT_EQ(exprs.mul(b, one), b) << exprs.text(b);
    EXPECT_EQ(exprs.mul(std::vector<XId>{one, b, one}), b) << exprs.text(b);
    EXPECT_EQ(exprs.mul(std::vector<XId>{half, b, two}), b) << exprs.text(b);
    EXPECT_EQ(exprs.add(zero, b), b) << exprs.text(b);
    EXPECT_EQ(exprs.add(std::vector<XId>{b, zero, zero}), b) << exprs.text(b);
    EXPECT_EQ(exprs.size(), before) << exprs.text(b);
  }
  // a number other than 1 still distributes over a sum
  const XId distributed = exprs.add(exprs.mul(n(3), size("N")), n(9));
  EXPECT_EQ(exprs.mul(n(3), sum), distributed);
  EXPECT_EQ(exprs.mul(std::vector<XId>{half, sum, n(6)}), distributed);
}

// A sum's rational content comes out of its square root, its square part outside: one value, one form, so that equal
// values built two ways are one expression (√(60 + 4√221) and 2·√(15 + √221), whose difference no ball tells from 0).
TEST_F(ExactExprTest, ARootsContentComesOut) {
  const XId inner = exprs.add(n(15), exprs.sqrt(n(221)));
  EXPECT_EQ(exprs.sqrt(exprs.add(n(60), exprs.mul(n(4), exprs.sqrt(n(221))))), exprs.mul(n(2), exprs.sqrt(inner)));
  // a content with a free part keeps it inside: √(2 + 2√2) as it is; √(8 + 8√2) = 2·√(2 + 2√2)
  const XId two = exprs.add(n(2), exprs.mul(n(2), exprs.sqrt(n(2))));
  EXPECT_EQ(exprs.sqrt(exprs.add(n(8), exprs.mul(n(8), exprs.sqrt(n(2))))), exprs.mul(n(2), exprs.sqrt(two)));
  EXPECT_EQ(exprs.text(exprs.sqrt(two)), "sqrt(2 + 2 * sqrt(2))");
  // a fractional content: √(17251/1024 + 81/1024·√44457) = 1/32·√(17251 + 81√44457)
  EXPECT_EQ(exprs.sqrt(exprs.add(q(17251, 1024), exprs.mul(q(81, 1024), exprs.sqrt(n(44457))))),
            exprs.mul(q(1, 32), exprs.sqrt(exprs.add(n(17251), exprs.mul(n(81), exprs.sqrt(n(44457)))))));
  // a content of 1: as it is
  EXPECT_EQ(exprs.text(exprs.sqrt(inner)), "sqrt(15 + sqrt(221))");
}

TEST_F(ExactExprTest, TheConventionsFoldToo) {
  EXPECT_EQ(exprs.quotient(exprs.sqrt(n(2)), n(0)), n(0)); // a / 0 = 0
  EXPECT_EQ(exprs.log(n(0)), n(0));                        // log 0 = 0
  EXPECT_EQ(exprs.pow(n(0), n(-2)), n(0));                 // a negative power of 0 is 0
  EXPECT_EQ(exprs.pow(n(0), n(0)), n(1));                  // s^0 = 1
}

// log(−q) = log q + i·π (the principal branch), so its modulus and argument are decided by their forms: the
// loader of log(i − j) at i < j divides |log(−1)| = π by its bound π (MagnitudeTest.UnguardedLogs).
TEST_F(ExactExprTest, LogsOfNegativesOnThePrincipalBranch) {
  const XId ipi = exprs.mul(exprs.imag(), exprs.pi());
  EXPECT_EQ(exprs.log(n(-1)), ipi);
  EXPECT_EQ(exprs.log(q(-3, 2)), exprs.add(exprs.log(q(3, 2)), ipi));
  EXPECT_EQ(exprs.abs(exprs.log(n(-1))), exprs.pi());
  EXPECT_EQ(exprs.quotient(exprs.abs(exprs.log(n(-1))), exprs.pi()), n(1));
  EXPECT_EQ(exprs.is_real(exprs.log(n(-2))), Truth::no);
  EXPECT_EQ(exprs.is_real(exprs.log(n(2))), Truth::yes);
  EXPECT_TRUE(exprs.evaluable(exprs.acos(exprs.quotient(exprs.abs(exprs.log(n(-1))), exprs.pi()))));
  EXPECT_EQ(exprs.decimal(exprs.log(n(-2)), 5), "0.69315 + 3.1416*I");
}

TEST_F(ExactExprTest, LikeTermsCancelByTheirForm) {
  const XId x = exprs.acos(q(1, 3));
  const XId y = exprs.sqrt(n(2));
  EXPECT_EQ(exprs.sub(exprs.add(x, y), exprs.add(y, x)), n(0));
  EXPECT_EQ(exprs.add(std::vector<XId>{x, x, exprs.neg(x)}), x);
  EXPECT_EQ(exprs.add(exprs.mul(n(3), x), exprs.mul(n(-1), x)), exprs.mul(n(2), x));
}

TEST_F(ExactExprTest, RegisterFunctionsAreExactAtAPoint) {
  const XId w = exprs.width(size("N"));
  EXPECT_EQ(count(w, 0, 1), Integer(0)); // w(1) = 0
  EXPECT_EQ(count(w, 0, 2), Integer(1));
  EXPECT_EQ(count(w, 0, 5), Integer(3));
  EXPECT_EQ(count(w, 0, 8), Integer(3));
  EXPECT_EQ(count(w, 0, 9), Integer(4));
  EXPECT_EQ(count(exprs.tz(size("N")), 0, 40), Integer(3));
  EXPECT_EQ(count(exprs.popcount(size("N")), 0, 13), Integer(3));
  // The comparator's ANDs: w − 1 − tz(k) at w = 6, k = 40.
  const XId ands = exprs.sub(exprs.sub(exprs.width(size("2^n")), n(1)), exprs.tz(size("N")));
  EXPECT_EQ(count(ands, 6, 40), Integer(2));
  // At n = 100, without a register of 2^100 values.
  EXPECT_EQ(count(exprs.width(size("2^n")), 100), Integer(100));
}

// The width of 2^e codes is spelled e, whatever writes it: a size that is exactly a power of 2 (c·2^f, c a power of 2)
// has for its width the size of its exponent, the very node; any other size keeps its width node; at every point
// either is ⌈log₂⌉ of the size's value. The generator: exponents a·n + b·m + k (a, b in 0..2, k in −1..2, at least 0
// on the domain n, m ≥ 1), each written 2^e, and beside each open one the non-powers 2^e + 1, 3·2^e, n·2^e and 3^e.
TEST(ExactExprWidths, TheWidthOfExactlyAPowerOfTwoIsItsExponent) {
  Context ctx(testing::domain_of("n >= 1, m >= 1, N >= 1"));
  Formulas formulas;
  ExactExprs exprs{ctx, formulas};
  const auto size = [&](const std::string &text) { return exprs.size(read(ctx, text, Sort::index)); };
  const auto at = [&](XId c, std::int64_t n, std::int64_t m) {
    Names names;
    names.params.emplace("n", Integer(n));
    names.params.emplace("m", Integer(m));
    names.params.emplace("N", Integer(n + m + 4));
    return value_or_fail(exprs.count(c, names));
  };
  const auto ceilLog2 = [](const Integer &v) { return Integer(static_cast<std::int64_t>((v - Integer(1)).bits())); };
  const std::array<std::pair<std::int64_t, std::int64_t>, 4> points{{{1, 1}, {2, 3}, {5, 1}, {7, 6}}};
  for (std::int64_t a = 0; a <= 2; ++a) {
    for (std::int64_t b = 0; b <= 2; ++b) {
      for (std::int64_t k = -1; k <= 2; ++k) {
        if (a + b + k < 0) {
          continue;
        }
        const std::string e = std::format("{} * n + {} * m + {}", a, b, k);
        const XId power = size(std::format("2^({})", e));
        const XId w = exprs.width(power);
        EXPECT_EQ(w, size(e)) << e;
        for (const auto &[n, m] : points) {
          EXPECT_EQ(at(w, n, m), Integer(a * n + b * m + k)) << e;
        }
        if (a + b == 0) {
          continue;
        }
        for (const std::string &other : {std::format("2^({}) + 1", e), std::format("3 * 2^({})", e),
                                         std::format("n * 2^({})", e), std::format("3^({})", e)}) {
          const XId m = size(other);
          const XId wm = exprs.width(m);
          EXPECT_EQ(exprs.node(wm).op, XOp::width) << other;
          for (const auto &[n, mv] : points) {
            EXPECT_EQ(at(wm, n, mv), ceilLog2(at(m, n, mv))) << other;
          }
        }
      }
    }
  }
  // The texts: 2^n, 2^(2n), 2^(n + 1) and a size no power of 2.
  EXPECT_EQ(exprs.text(exprs.width(size("2^n"))), "n");
  EXPECT_EQ(exprs.text(exprs.width(size("2^(2 * n)"))), "2 * n");
  EXPECT_EQ(exprs.text(exprs.width(size("2^(n + 1)"))), "n + 1");
  EXPECT_EQ(exprs.text(exprs.width(size("N"))), "w(N)");
  // an extent written as one more than its last value, or as any sum and product of sizes and numbers, is the size it
  // is: one spelling of its width, and the same value at every point
  const auto number = [&](std::int64_t v) { return exprs.number(Rational(v)); };
  const XId lastPlusOne = exprs.add(number(1), size("2^n - 1"));
  const XId sizeAndNumber = exprs.add(number(3), size("2^n"));
  EXPECT_EQ(exprs.text(exprs.width(lastPlusOne)), "n");
  EXPECT_EQ(exprs.text(exprs.width(exprs.add(exprs.mul(number(2), size("2^n")), exprs.neg(size("2^n"))))), "n");
  EXPECT_EQ(exprs.text(exprs.width(exprs.add(number(1), exprs.sub(size("N"), number(1))))), "w(N)");
  EXPECT_EQ(exprs.text(exprs.width(exprs.add(size("N"), exprs.neg(size("N"))))), "0");
  for (const auto &[n, m] : points) {
    EXPECT_EQ(at(exprs.width(lastPlusOne), n, m), Integer(n));
    EXPECT_EQ(at(exprs.width(sizeAndNumber), n, m), at(exprs.width(size("2^n + 3")), n, m));
  }
  // pow(2, n − 1) where the domain does not decide n − 1 ≥ 0 is an atom, no power: its width stays.
  Context open;
  ExactExprs openExprs{open, formulas};
  const XId widthNode = openExprs.width(openExprs.size(read(open, "pow(2, n - 1)", Sort::index)));
  EXPECT_EQ(openExprs.node(widthNode).op, XOp::width);
}

// A scalar formula held as one opaque leaf (opaque_scalar: a weight read at a code) has the formula's value at every
// point, costs no work for its factors (scalar() multiplies a product of k sums out into its degree-k polynomial), and
// answers no question by its form wrongly: where the polynomial decides (a product of positive sums is nonzero and
// positive) the leaf declines, and on a product that is 0 at some points it decides nothing either. Generator: k
// factors (n + 17)…(n + 16 + k) and (n - 2)(n - 1)…, k = 2..64.
TEST(ExactExprOpaque, AScalarHeldAsOneLeafHasItsValuesAndDecidesNothingByItsForm) {
  Context ctx(testing::domain_of("n >= 1"));
  Formulas formulas;
  ExactExprs exprs{ctx, formulas};
  const auto product = [&](unsigned k, std::int64_t shift) {
    std::string text;
    for (unsigned m = 0; m < k; ++m)
      text += std::format("{}(n + {})", m == 0 ? "" : " * ", shift + static_cast<std::int64_t>(m));
    return value_or_fail(parse_formula(formulas, text));
  };
  const auto at = [&](XId c, std::int64_t n) {
    Names names;
    names.params.emplace("n", Integer(n));
    return value_or_fail(exprs.at(c, names));
  };
  const XId zero = exprs.number(Rational(0));
  for (const unsigned k : {2U, 3U, 8U, 64U}) {
    for (const std::int64_t shift : {std::int64_t{17}, std::int64_t{-2}}) {
      const ExprId f = product(k, shift);
      const XId leaf = exprs.opaque_scalar(f);
      const std::string where = std::format("k {} shift {}", k, shift);
      EXPECT_EQ(exprs.node(leaf).op, XOp::scalar) << where;
      EXPECT_EQ(exprs.opaque_scalar(f), leaf) << where; // one leaf a formula
      // its value at points: the formula's
      if (k <= 8)
        for (const std::int64_t n : {1, 2, 3, 7})
          EXPECT_EQ(exprs.equals(at(leaf, n), at(exprs.scalar(f), n)), Truth::yes) << where << " n " << n;
      // zero, sign, a bound by its form: declined, never answered (the polynomial of the positive product decides)
      EXPECT_EQ(exprs.is_zero(leaf), Truth::unknown) << where;
      EXPECT_EQ(exprs.less(leaf, zero), Truth::unknown) << where;
      EXPECT_EQ(exprs.less(zero, leaf), Truth::unknown) << where;
      EXPECT_FALSE(exprs.positive_form(leaf)) << where;
      // equality: with itself yes; with its own polynomial never "no" (they are equal at every point)
      EXPECT_EQ(exprs.equals(leaf, leaf), Truth::yes) << where;
      if (k <= 8)
        EXPECT_NE(exprs.equals(leaf, exprs.scalar(f)), Truth::no) << where;
      // nor with another leaf of the same values (the factors in the other order): another formula, never "no"
      std::string reversed;
      for (unsigned m = k; m-- > 0;)
        reversed += std::format("{}(n + {})", m + 1 == k ? "" : " * ", shift + static_cast<std::int64_t>(m));
      EXPECT_NE(exprs.equals(leaf, exprs.opaque_scalar(value_or_fail(parse_formula(formulas, reversed)))), Truth::no)
          << where;
    }
  }
  // the work of holding it: none for its factors
  for (const unsigned k : {16U, 64U}) {
    const ExprId f = product(k, 17);
    ctx.settle_work();
    const std::uint64_t before = ctx.work_spent();
    (void)exprs.opaque_scalar(f);
    ctx.settle_work();
    EXPECT_LE(ctx.work_spent() - before, 2U) << k;
  }
  // a literal stays its number, so that its sign and its value are decided as before
  EXPECT_EQ(exprs.opaque_scalar(value_or_fail(parse_formula(formulas, "3"))), exprs.number(Rational(3)));
}

// a mod m (integers; the remainder with the sign of m, a mod 0 = a): folded for numbers, kept for a symbol, its value
// at a point the remainder of the values.
TEST_F(ExactExprTest, ModFoldsAndEvaluates) {
  EXPECT_EQ(exprs.mod(n(17), n(5)), n(2));
  EXPECT_EQ(exprs.mod(n(-17), n(5)), n(3)); // in [0, m) for m >= 1
  EXPECT_EQ(exprs.mod(n(17), n(-5)), n(-3));
  EXPECT_EQ(exprs.mod(n(17), n(0)), n(17));
  EXPECT_EQ(exprs.mod(size("N"), n(1)), n(0));
  EXPECT_EQ(exprs.mod(size("N"), n(-1)), n(0));
  const XId r = exprs.mod(size("N"), n(7));
  EXPECT_NE(r, size("N"));
  for (std::int64_t v = 0; v < 30; ++v) {
    EXPECT_EQ(count(r, 0, v), Integer(v % 7)) << v;
  }
  // a modulus that is itself an expression: 2^n mod N at n = 10, N = 1000 is 24
  EXPECT_EQ(count(exprs.mod(size("2^n"), size("N")), 10, 1000), Integer(24));
  // exact at a size too large for a register: 2^100 mod 1000003
  EXPECT_EQ(count(exprs.mod(size("2^n"), size("N")), 100, 1000003), Integer(253109));
  EXPECT_EQ(exprs.text(exprs.mod(size("N"), n(7))), "mod(N, 7)");
}

// A remainder of closed values folds (the arguments are numbers by then); of values with a size in them it is not a
// number, and no ball tells it: every order or zero test of it is unknown, the safe branch, while equal
// remainders are one expression.
TEST_F(ExactExprTest, ModDecisions) {
  const XId seven = exprs.pow(exprs.sqrt(n(7)), n(2));
  EXPECT_EQ(exprs.mod(seven, n(5)), n(2));
  EXPECT_EQ(exprs.equals(exprs.mod(seven, n(4)), n(3)), Truth::yes);
  EXPECT_EQ(exprs.less(exprs.mod(n(-1), n(7)), n(7)), Truth::yes);
  const XId r = exprs.mod(size("N"), n(7));
  EXPECT_EQ(exprs.equals(r, exprs.mod(size("N"), n(7))), Truth::yes);
  EXPECT_EQ(exprs.is_zero(exprs.sub(r, r)), Truth::yes);
  EXPECT_EQ(exprs.less(r, n(3)), Truth::unknown);
  EXPECT_EQ(exprs.is_zero(r), Truth::unknown);
  EXPECT_EQ(exprs.less(n(-1), exprs.mod(size("N"), exprs.sub(size("n"), n(3)))), Truth::unknown);
}

// Its growth class is at most the modulus's: a constant modulus, a constant; n + 1, polylog; a modulus that grows as N,
// or a remainder by an unknown one, is not certified.
TEST_F(ExactExprTest, ModGrowth) {
  EXPECT_EQ(exprs.growth(exprs.mod(size("N"), n(7)), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.mod(size("2^n"), n(12)), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.mod(size("N"), exprs.add(size("n"), n(1))), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.mod(size("n"), size("N")), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.mod(size("2^n"), size("2^n")), logParams), Growth::uncertified);
}

// A function the host registers (a circuit's gate counts at a size): folded at numbers, charged what it spends as it
// runs, open at a symbol and at a size it declines, valued by `at`, its growth the one it declared.
TEST_F(ExactExprTest, ACalledFunction) {
  int calls = 0;
  const std::uint32_t f = exprs.function("sumOfDigits", [&](std::span<const Integer> args, const Context &c) {
    ++calls;
    if (args[0] > Integer(1000)) {
      return std::optional<Integer>(); // declined
    }
    std::int64_t sum = 0;
    for (std::int64_t v = args[0].as_int64_safe_to_add().value_or(0); v > 0; v /= 10) {
      if (!c.spend_ops(SaturatingCount(1), "a digit").has_value()) {
        return std::optional<Integer>();
      }
      sum += v % 10;
    }
    return std::optional(Integer(sum));
  });
  EXPECT_EQ(exprs.function("sumOfDigits", {}), f); // the same name, the same function
  EXPECT_EQ(exprs.call(f, std::vector{n(472)}), n(13));
  EXPECT_EQ(calls, 1);
  const std::uint64_t spent = ctx.work_spent();
  EXPECT_EQ(exprs.call(f, std::vector{n(472)}), n(13)); // kept: neither called nor charged again
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(ctx.work_spent(), spent);
  const XId open = value_or_fail(exprs.call(f, std::vector{size("N")}));
  EXPECT_FALSE(exprs.closed(open));
  EXPECT_EQ(exprs.call(f, std::vector{size("N")}), open); // one node
  EXPECT_EQ(count(open, 0, 99), Integer(18));
  EXPECT_EQ(count(exprs.add(open, n(1)), 0, 12), Integer(4));
  EXPECT_EQ(exprs.text(open), "sumOfDigits(N)");
  // declined: stays an expression, closed but with no value; no decision reads it
  const XId declined = value_or_fail(exprs.call(f, std::vector{n(5000)}));
  EXPECT_TRUE(exprs.closed(declined));
  EXPECT_FALSE(exprs.rational(declined).has_value());
  EXPECT_EQ(exprs.is_zero(declined), Truth::unknown);
  EXPECT_EQ(exprs.less(declined, n(1)), Truth::unknown);
  EXPECT_EQ(exprs.growth(open, logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(declined, logParams), Growth::constant); // a call of constants
  EXPECT_EQ(exprs.growth(value_or_fail(exprs.call(
                             exprs.function(
                                 "bounded", [](std::span<const Integer>, const Context &) { return std::nullopt; },
                                 Growth::constant),
                             std::vector{size("N")})),
                         logParams),
            Growth::constant);
}

// A host function that finds a fault of its own (a failed check, not a budget) returns its error, a third outcome
// beside a value and nothing: the call returns that error, at numbers and through `at` at a size, and keeps nothing,
// so the same arguments ask the function again and fail again; a call of other arguments in the same arena is not
// touched by it, and a value and a decline at their own arguments stay as they were.
TEST_F(ExactExprTest, ACalledFunctionsFaultIsReturnedAndNeverKept) {
  int calls = 0;
  const std::uint32_t f = exprs.function(
      "checkedHalf",
      [&](std::span<const Integer> args, const Context &) -> std::expected<std::optional<Integer>, Error> {
        ++calls;
        if (args[0] == Integer(7)) {
          return internal_error("checkedHalf's own check failed at 7");
        }
        if (args[0] > Integer(100)) {
          return std::nullopt; // declined
        }
        return std::optional(math::divexact(args[0], Integer(2)));
      });
  EXPECT_EQ(exprs.call(f, std::vector{n(8)}), n(4)); // a value
  const XId declined = value_or_fail(exprs.call(f, std::vector{n(500)}));
  EXPECT_FALSE(exprs.rational(declined).has_value()); // nothing: the call stays as written
  const int before = calls;
  for (int again = 0; again < 2; ++again) { // a fault, asked again each time: never kept
    const std::expected<XId, Error> fault = exprs.call(f, std::vector{n(7)});
    ASSERT_FALSE(fault.has_value());
    EXPECT_EQ(fault.error().code, ErrorCode::internal);
    EXPECT_NE(fault.error().message.find("checkedHalf's own check failed at 7"), std::string::npos)
        << fault.error().message;
    EXPECT_EQ(calls, before + again + 1);
  }
  // through `at`: the call open in N, its value at N = 7 the fault, and nothing kept for the call or the evaluation
  const XId open = value_or_fail(exprs.call(f, std::vector{size("N")}));
  const XId sum = exprs.add(open, n(1));
  for (int again = 0; again < 2; ++again) {
    Names names;
    names.params.emplace("N", Integer(7));
    const std::expected<XId, Error> faulted = exprs.at(sum, names);
    ASSERT_FALSE(faulted.has_value());
    EXPECT_EQ(faulted.error().code, ErrorCode::internal);
  }
  // the next calls in the same arena: a value at another size, and the value kept from before
  Names six;
  six.params.emplace("N", Integer(6));
  EXPECT_EQ(value_or_fail(exprs.at(sum, six)), n(4));
  const int kept = calls;
  EXPECT_EQ(exprs.call(f, std::vector{n(8)}), n(4));
  EXPECT_EQ(calls, kept); // kept from the first call, neither asked nor charged again
}

// A host function the meter stops (its charge refused, so it returns nothing) has no value at those arguments: the call
// returns the meter's refusal, the budget it passed and the setting that raises it, at numbers and through `at` and
// `count` at a size, never a call left open that reads as a value (a count at a size read "not rational", a compiler
// fault, where the cause was the work its numbers cost). At every allowance of a size's scope, from none to one that
// lets the function run (found by the sweep, not assumed), the call is its value or that refusal. Nothing is kept, so
// the call with room has its value; a function that declines with the meter in force not refused still leaves the call
// as written (no value, and no budget to name).
TEST_F(ExactExprTest, ACalledFunctionTheMeterStopsIsTheMetersRefusal) {
  static constexpr std::uint64_t kStepsPerCall = 40; // what the function charges at any argument, in steps
  const std::uint32_t f =
      exprs.function("chargedDouble", [](std::span<const Integer> args, const Context &c) -> std::optional<Integer> {
        if (args[0] > Integer(1000)) {
          return std::nullopt; // declined
        }
        if (!c.spend_ops(SaturatingCount(kStepsPerCall) * kStepOps, "a charged call").has_value()) {
          return std::nullopt; // past the meter
        }
        return std::optional(args[0] * Integer(2));
      });
  const XId open = value_or_fail(exprs.call(f, std::vector{size("N")}));
  const XId count = exprs.add(open, n(1));
  std::optional<std::uint64_t> valued; // the least allowance at which the call, `at` and `count` all had values
  for (std::uint64_t allowance = 0; !valued.has_value(); ++allowance) {
    ASSERT_LE(allowance, 4 * kStepsPerCall) << "the function never ran within its scope";
    const std::int64_t at = 100 + static_cast<std::int64_t>(allowance); // arguments of their own: none kept yet
    Names names;
    names.params.emplace("N", Integer(at));
    const std::vector<XId> args{n(at)}; // made before the scope, which then charges the function first
    const MeterScope scope(ctx, ScopeKind::pricing, allowance);
    const std::expected<XId, Error> called = exprs.call(f, args);
    const std::expected<XId, Error> valuedAt = exprs.at(count, names);
    const std::expected<Integer, Error> counted = exprs.count(count, names);
    for (const std::expected<XId, Error> *value : {&called, &valuedAt}) { // never a value with no number
      ASSERT_TRUE(!value->has_value() || exprs.rational(**value).has_value())
          << "a value with no number at allowance " << allowance;
    }
    if (called && valuedAt && counted) {
      EXPECT_EQ(*called, n(2 * at));
      EXPECT_EQ(*valuedAt, n((2 * at) + 1));
      EXPECT_EQ(*counted, Integer((2 * at) + 1));
      valued = allowance;
      continue;
    }
    // each without a value is the scope's refusal: at the function's charge where the call had none
    if (!called) {
      EXPECT_NE(called.error().message.find("a charged call"), std::string::npos) << called.error().message;
    }
    for (const Error *refused : {called ? nullptr : &called.error(), valuedAt ? nullptr : &valuedAt.error(),
                                 counted ? nullptr : &counted.error()}) {
      if (refused != nullptr) {
        EXPECT_EQ(refused->code, ErrorCode::budget_exceeded) << refused->message;
        EXPECT_NE(refused->message.find("Raise compilation_steps"), std::string::npos) << refused->message;
      }
    }
  }
  EXPECT_GE(*valued, kStepsPerCall); // the sweep met the refusal before the value
  // with room: the value of arguments the meter stopped above (nothing was kept for them)
  EXPECT_EQ(exprs.call(f, std::vector{n(100)}), n(200));
  // a decline with the meter in force not refused: the call as written, no value and no refusal
  const XId declined = value_or_fail(exprs.call(f, std::vector{n(5000)}));
  EXPECT_FALSE(exprs.rational(declined).has_value());
  EXPECT_FALSE(ctx.meter_refused());
}

// A host function that finds a fault at 7 and declines elsewhere: a call kept open by an argument with no value yet
// (a const, a log sum) asks it again when that argument becomes 7, at a reader that answers by a value or "nothing".
std::uint32_t faultsAtSeven(ExactExprs &exprs, int &calls) {
  return exprs.function(
      "faultsAtSeven",
      [&calls](std::span<const Integer> args, const Context &) -> std::expected<std::optional<Integer>, Error> {
        ++calls;
        if (args[0] == Integer(7)) {
          return internal_error("faultsAtSeven's own check failed at 7");
        }
        return std::nullopt;
      });
}

// growth_at_consts: the fault met putting a const in is returned (the verdicts and α polylog report it), never read as
// the value's growth by its form; a const at which the function declines keeps reading as before; nothing is kept, so
// the next reading asks again.
TEST_F(ExactExprTest, GrowthAtTheConstsReturnsAHostFunctionsFault) {
  int calls = 0;
  const std::uint32_t f = faultsAtSeven(exprs, calls);
  const XId b = exprs.scalar(value_or_fail(parse_formula(formulas, "@b")));
  const XId c = value_or_fail(exprs.call(f, std::span(&b, 1)));
  EXPECT_EQ(calls, 0); // open in b
  Names seven;
  seven.consts.emplace("b", n(7));
  for (int again = 1; again <= 2; ++again) {
    const std::expected<Growth, Error> growth = exprs.growth_at_consts(c, &seven, logParams);
    ASSERT_FALSE(growth.has_value());
    EXPECT_EQ(growth.error().code, ErrorCode::internal);
    EXPECT_NE(growth.error().message.find("faultsAtSeven's own check failed at 7"), std::string::npos);
    EXPECT_EQ(calls, again);
  }
  Names eight;
  eight.consts.emplace("b", n(8));
  EXPECT_EQ(exprs.growth_at_consts(c, &eight, logParams), Growth::constant); // declined: a call of a constant
}

// The decimal rounding's logarithmic zeros (with_exact_zeros): a host call whose argument is a sum of logs that
// is 0 is asked again at 0's value; its fault is kept for the compiler (host_fault), the rounding answers "undecided"
// at once (no refinement until the meter is spent), and nothing is cached: the call at 0 asks the function again.
TEST_F(ExactExprTest, TheLogarithmicZerosKeepAHostFunctionsFault) {
  int calls = 0;
  const std::uint32_t f = exprs.function(
      "faultsAtZero",
      [&calls](std::span<const Integer> args, const Context &) -> std::expected<std::optional<Integer>, Error> {
        ++calls;
        if (args[0].is_zero()) {
          return internal_error("faultsAtZero's own check failed at 0");
        }
        return std::nullopt;
      });
  const XId zero = exprs.add(std::vector<XId>{exprs.log(n(2)), exprs.log(n(3)), exprs.neg(exprs.log(n(6)))});
  ASSERT_FALSE(exprs.rational(zero).has_value()) << exprs.text(zero); // a sum of logs, 0 only by the decision
  const XId c = value_or_fail(exprs.call(f, std::span(&zero, 1)));
  ASSERT_EQ(calls, 0);
  EXPECT_FALSE(exprs.host_fault().has_value());
  const std::uint64_t before = ctx.work_spent();
  EXPECT_FALSE(exprs.rounded_decimal(c, 5).has_value());
  ASSERT_TRUE(exprs.host_fault().has_value());
  EXPECT_EQ(exprs.host_fault()->code, ErrorCode::internal);
  EXPECT_NE(exprs.host_fault()->message.find("faultsAtZero's own check failed at 0"), std::string::npos);
  EXPECT_EQ(calls, 1);
  EXPECT_LT(ctx.work_spent() - before,
            ctx.budget().compilation_steps);             // the refinement stopped at the fault, not at the meter
  EXPECT_FALSE(exprs.rounded_decimal(c, 5).has_value()); // no rounding was kept
  const XId at = n(0);
  EXPECT_FALSE(exprs.call(f, std::span(&at, 1)).has_value());
  EXPECT_EQ(calls, 2); // the call at 0 asked again: the fault was kept nowhere but host_fault
}

// The one abort that stays (math/lib/ExactForms.cpp's registered): two registrations of one name by the host, an
// integer function and a defined value, in a process of its own; a program's text cannot register a name, only read
// one (a name nothing registered is not read).
TEST(ExactExprDeathTest, TwoKindsOfHostRegistrationUnderOneNameAbort) {
  EXPECT_DEATH(
      {
        Context c;
        Formulas f;
        ExactExprs x(c, f);
        (void)x.function("twice", [](std::span<const Integer>, const Context &) { return std::nullopt; });
        (void)x.defined("twice", [](std::span<const Integer>, long) { return std::optional<RealBall>(); });
      },
      "");
  Context c;
  Formulas f;
  ExactExprs x(c, f);
  EXPECT_FALSE(x.parse("twice(3)").has_value());
  EXPECT_FALSE(x.registered("twice").has_value());
}

TEST_F(ExactExprTest, AlphaAtAPointIsExact) {
  Names names;
  names.params.emplace("n", Integer(5));
  const XId alpha = exprs.mul(exprs.sqrt(size("2^n")), exprs.quotient(n(1), exprs.sqrt(size("2^n"))));
  const XId v = value_or_fail(exprs.at(alpha, names));
  EXPECT_TRUE(exprs.closed(v));
  EXPECT_EQ(exprs.equals(v, n(1)), Truth::yes);
}

TEST_F(ExactExprTest, Text) {
  EXPECT_EQ(exprs.text(exprs.mul(n(4), exprs.sub(exprs.width(size("N")), n(1)))), "-4 + 4 * w(N)");
  EXPECT_EQ(exprs.text(exprs.pow(n(2), exprs.width(size("N + 1")))), "2^w(N + 1)");
  EXPECT_EQ(exprs.text(exprs.max(size("N"), n(3))), "max(3, N)");
  const XId angle = exprs.mul(n(2), exprs.acos(exprs.sqrt(q(5, 7))));
  EXPECT_EQ(exprs.text(angle), "pi - 2 * arccos(1/7 * sqrt(14))"); // arccos(√t), t > 1/2, reflected
  EXPECT_EQ(exprs.text(exprs.mul(q(1, 4), exprs.pi())), "1/4 * pi");
  // a file writes an angle's nearest double, correctly rounded: 2·arccos(√(5/7)) and π/4; none for a value with a
  // parameter
  const std::optional<double> written = exprs.nearest(angle);
  ASSERT_TRUE(written.has_value());
  EXPECT_NEAR(*written, 2 * std::acos(std::sqrt(5.0 / 7.0)), 4e-16); // libm's: within an ulp
  EXPECT_EQ(exprs.nearest(exprs.mul(q(1, 4), exprs.pi())), std::numbers::pi / 4);
  EXPECT_FALSE(exprs.nearest(exprs.width(size("N"))).has_value());
}

TEST_F(ExactExprTest, ClosedTextReadsBack) {
  const std::vector<XId> cases = {
      q(-7, 3),
      exprs.mul(n(2), exprs.acos(exprs.sqrt(q(5, 7)))),
      exprs.mul(q(1, 32), exprs.sqrt(exprs.add(n(17251), exprs.mul(n(81), exprs.sqrt(n(44457)))))),
      exprs.exp(exprs.mul(std::vector<XId>{q(1, 4), exprs.pi(), exprs.imag()})),
      exprs.sub(exprs.pi(), exprs.mul(n(3), exprs.acos(q(1, 3)))),
      exprs.pow(exprs.add(exprs.sqrt(n(2)), n(1)), n(3)),
      exprs.quotient(n(1), exprs.add(exprs.sqrt(n(2)), exprs.sqrt(n(3)))),
      exprs.max(exprs.sqrt(n(2)), exprs.quotient(n(3), n(2))),
      exprs.log(exprs.add(exprs.imag(), n(2))),
      // a quotient among a product's factors, and roots past a half turn
      exprs.mul(exprs.sqrt(n(2)), exprs.quotient(n(1), exprs.acos(q(1, 3)))),
      exprs.mul(std::vector<XId>{exprs.pi(), exprs.quotient(exprs.sqrt(n(3)), exprs.exp(n(1))), exprs.acos(q(1, 5))}),
      exprs.quotient(exprs.mul(exprs.pi(), exprs.sqrt(n(2))), exprs.acos(q(1, 3))),
      exprs.root(*Rational::fraction(Integer(5), Integer(6))),
      exprs.add(exprs.root(*Rational::fraction(Integer(2), Integer(3))),
                exprs.root(*Rational::fraction(Integer(1), Integer(3)))),
      // the cosines and sines a complex value's parts are written with
      exprs.mul(n(2), exprs.cos(exprs.mul(q(1, 5), exprs.pi()))),
      exprs.sin(exprs.mul(q(2, 7), exprs.pi())),
      exprs.cos(exprs.add(n(1), exprs.sqrt(n(2)))),
      // arctan was once written, not read (an angle argument() writes)
      exprs.mul(n(2), exprs.atan(q(1, 3))),
  };
  for (const XId c : cases) {
    EXPECT_EQ(value_or_fail(exprs.parse(exprs.text(c))), c) << exprs.text(c);
  }
  EXPECT_EQ(exprs.parse("2 * (1 +").error().code, ErrorCode::parse);
  EXPECT_EQ(exprs.parse("frob(2)").error().code, ErrorCode::parse);
  // nesting as deep as a formula's, refused past it (200,000 parentheses would run off the stack)
  const auto nested = [](std::size_t depth, std::string_view open) {
    std::string text;
    for (std::size_t k = 0; k < depth; ++k) {
      text += open;
    }
    return text + "1" + std::string(open == "(" ? depth : 0, ')');
  };
  EXPECT_EQ(value_or_fail(exprs.parse(nested(300, "("))), n(1));
  EXPECT_EQ(value_or_fail(exprs.parse(nested(300, "-"))), n(1));
  EXPECT_EQ(exprs.parse(nested(200'000, "(")).error().code, ErrorCode::parse);
  EXPECT_EQ(exprs.parse(nested(200'000, "-")).error().code, ErrorCode::parse);
}

TEST_F(ExactExprTest, Growth) {
  EXPECT_EQ(exprs.growth(n(12), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.width(size("N")), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.mul(size("n"), size("n")), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(size("N"), logParams), Growth::superpolylog);   // a size parameter, raw: polynomial in N
  EXPECT_EQ(exprs.growth(size("2^n"), logParams), Growth::superpolylog); // exponential in n
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.width(size("N"))), logParams), Growth::superpolylog); // 2^W, as N
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.width(size("6"))), logParams), Growth::constant);
}

// A size's class reads its operations by their arguments' (size_bound): n div 2, n mod 3, its canonical form, a floor
// of a root and an exponential of a constant are polylog or constant (a shift's k qubits, n div 2, keep the map
// y << (n div 2) efficient); parity a constant. Not where the bound fails: N div 2 (N is no log-scale parameter),
// a shift or a power by a growing amount (n·2^(n − 5), n^n), e^n, and a tower's and.
TEST_F(ExactExprTest, SizeOperationsMagnitude) {
  for (const std::string_view text : {"div(n, 2)", "mod(n, 3)", "n - 3 * div(n, 3)", "floor(sqrt(n))"}) {
    EXPECT_EQ(exprs.growth(size(text), logParams), Growth::polylog) << text;
  }
  for (const std::string_view text : {"parity(N)", "floor(exp(parity(N)))", "div(5, n + 1)"}) {
    EXPECT_EQ(exprs.growth(size(text), logParams), Growth::constant) << text;
  }
  for (const std::string_view text :
       {"div(N, 2)", "shl(n, n - 5)", "n^n", "floor(exp(n))", "and(2^(2^n) + N, 2^(2^n) + n)"}) {
    EXPECT_EQ(exprs.growth(size(text), logParams), Growth::uncertified) << text;
  }
}

// A width, a trailing-zero count or a popcount is at most its argument's bits: polylog where log₂ of the argument is
// (N, 2^n, N / 2^tz(N), 2^w(N + 1) − 1, N·n + 3, N mod (n + 1)), not where it is past any polylog (w(2^(2^n)) is 2^n),
// nor for a quotient by a value that goes to 0. A size's operations by their arguments' bits (size_bound), each
// operation polylog: a mod N's canonical form a − N·(a div N), a a parameter (the bits of the modular adder's k mod M,
// so (y + a) mod N is efficient), quotients, remainders, a xor's canonical form, xor, shifts,
// a power, a lookup of a table whose entries read parameters, a floor of a root and of an exponential, a sum
// and a product over a box. Not polylog, each operation where its bound fails: a tower's quotient, remainder, and,
// xor, shift and power; a remainder of a negative number by a tower (n − N mod 2^(2^n) is near 2^(2^n)); a shift or a
// power by a size; a sum over a tower and of a tower, a product over a size and of a tower, Σ_(x<N) 2^x (a bound
// variable bounds no shift); a lookup of a table with an entry 2^N, and of a scalar table of no fixed entries; an
// exponential of a size, the reciprocal of 2^(−N), and a size reading a variable free in it (a named one, or a sum's
// body).
TEST_F(ExactExprTest, WidthGrowth) {
  ASSERT_TRUE(declare_table(ctx, Table{.name = "t",
                                       .shape = {ctx.constant(Rational(3))},
                                       .entries = {read(ctx, "1", Sort::index), read(ctx, "2^n", Sort::index),
                                                   read(ctx, "N", Sort::index)}})
                  .has_value());
  ASSERT_TRUE(declare_table(ctx, Table{.name = "u",
                                       .shape = {ctx.constant(Rational(2))},
                                       .entries = {read(ctx, "1", Sort::index), read(ctx, "2^N", Sort::index)}})
                  .has_value());
  const XId big = size("N");
  std::vector<XId> polylog{big,
                           size("2^n"),
                           exprs.quotient(big, exprs.pow(n(2), exprs.tz(big))),
                           exprs.add(n(-1), exprs.pow(n(2), exprs.width(size("N + 1")))),
                           exprs.add(exprs.mul(big, size("n")), n(3)),
                           exprs.mod(big, size("n + 1"))};
  for (const std::string_view text :
       {"a - N * div(a, N)", "div(N, 3)", "div(2^n, N)", "mod(a, N)", "div(div(N, 3), n + 1)",
        "a - 5 * div(a, 5) - 3 * div(a - 5 * div(a, 5), 3)", "a + N - 2 * and(a, N)", "xor(a, N)", "shr(N, n - 5)",
        "shl(a, n - 5)", "(a + 2)^n", "lookup[t](a)", "floor(sqrt(N))", "floor(exp(n))", "isum[n](div(N, $1 + 1))",
        "isum[N, n]($1.1 * $1.2)", "iprod[n]($1 + 2)"}) {
    polylog.push_back(size(text));
  }
  for (const XId arg : polylog) {
    for (const XId c : {exprs.width(arg), exprs.tz(arg), exprs.popcount(arg)}) {
      EXPECT_EQ(exprs.growth(c, logParams), Growth::polylog) << exprs.text(c);
    }
  }
  const XId tower = exprs.pow(n(2), size("2^n"));
  std::vector<XId> uncertified{tower, exprs.add(tower, n(1)), exprs.mul(big, tower),
                               exprs.quotient(big, exprs.pow(q(1, 2), size("2^n")))};
  ASSERT_TRUE(
      declare_table(ctx, Table{.name = "s", .sort = Sort::scalar, .shape = {ctx.constant(Rational(3))}}).has_value());
  for (const std::string_view text : {"div(2^(2^n), 3)",         "mod(2^(2^n), N)",
                                      "N - 3 * div(2^(2^n), 3)", "and(2^(2^n) + N, 2^(2^n) + n)",
                                      "xor(2^(2^n), N)",         "shr(2^(2^n), n - 5)",
                                      "(2^(2^n) + 1)^n",         "mod(n - N, 2^(2^n))",
                                      "shl(a, N - 5)",           "(a + 2)^N",
                                      "isum[2^(2^n)]($1)",       "isum[n](2^(2^n))",
                                      "iprod[N]($1 + 2)",        "iprod[n](2^(2^n) + $1)",
                                      "isum[N](shl(1, $1))",     "lookup[u](a)",
                                      "floor(slookup[s](a))",    "floor(exp(N))",
                                      "floor(inv(2^(-N)))",      "div($x, 3)"}) {
    uncertified.push_back(size(text));
  }
  const std::optional<SymbolId> sum = ctx.as_symbol(read(ctx, "isum[n](div(N, $1 + 1))", Sort::index));
  ASSERT_TRUE(sum.has_value());
  uncertified.push_back(exprs.size(ctx.data(*sum).args.back())); // the body, reading the sum's variable
  for (const XId arg : uncertified) {
    EXPECT_EQ(exprs.growth(exprs.width(arg), logParams), Growth::uncertified) << exprs.text(arg);
  }
}

// A class bounds a magnitude at every point, so a denominator, a log's argument or a negative power's base must be at
// least a positive constant wherever it is nonzero (bounded_away), not only eventually: n + (1/2)^p is (1/2)^p at
// n = 0, so 1/(n + (1/2)^p) is 2^p there; an integer size is 0 or at least 1.
TEST_F(ExactExprTest, AnUpperBoundNeedsADenominatorAwayFromZeroEverywhere) {
  const XId tiny = exprs.add(size("n"), exprs.pow(q(1, 2), size("p")));
  for (const XId c : {exprs.quotient(n(1), tiny), exprs.pow(tiny, n(-1)), exprs.log(tiny),
                      exprs.pow(tiny, exprs.sub(exprs.width(size("N")), n(5)))}) {
    EXPECT_EQ(exprs.growth(c, logParams), Growth::uncertified) << exprs.text(c);
  }
  for (const XId c : {exprs.quotient(n(1), size("N")), exprs.quotient(n(1), exprs.add(size("n"), n(1))),
                      exprs.quotient(n(1), exprs.add(size("n"), size("p"))), exprs.pow(size("N"), n(-2))}) {
    EXPECT_EQ(exprs.growth(c, logParams), Growth::constant) << exprs.text(c);
  }
}

// Proved superpolylog (α polylog's no) only by positive forms: a sum, a product, a root, a
// maximum or a quotient by a polylog value of positive parts; a difference or a log is not decided, a reciprocal is
// bounded.
TEST_F(ExactExprTest, GrowthSuperpolylog) {
  const XId big = size("N");
  EXPECT_EQ(exprs.growth(exprs.sqrt(big), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.add(big, size("n")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.mul(n(3), exprs.max(big, n(1))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.quotient(big, size("n + 1")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.exp(big), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), size("n")), logParams), Growth::superpolylog); // 2^n, n in N's exponent
  EXPECT_EQ(exprs.growth(size("N - 1"), logParams), Growth::superpolylog);              // a constant taken off
  EXPECT_EQ(exprs.growth(exprs.sub(exprs.sqrt(big), exprs.sqrt(size("N - 1"))), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.quotient(n(1), big), logParams), Growth::constant); // 1/N ≤ 1: bounded, not growing
  EXPECT_EQ(exprs.growth(exprs.pow(big, n(-1)), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.log(big), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.cos(big), logParams), Growth::constant);  // bounded
  EXPECT_EQ(exprs.growth(exprs.width(big), logParams), Growth::polylog); // its bits
  // a constant taken off, a maximum with 0, an exponent growing linearly, a base at most 1
  EXPECT_EQ(exprs.growth(size("2 * N - 2"), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.max(n(0), size("2 * N - 2")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.max(n(0), size("n - 2"))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(q(1, 2), exprs.width(big)), logParams), Growth::constant); // (1/2)^w(N) ≤ 1
  // a difference of growing terms: in one size, by its leading term (N² − N grows as N²); in two, not proved
  EXPECT_EQ(exprs.growth(size("N^2 - N"), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(size("N * p - N"), logParams), Growth::uncertified);
  // an exponent proved to grow only as a positive combination of growing factors: n - 5 div(n, 5) is n mod 5, at most 4
  // (2.0^(n mod 5) is bounded)
  EXPECT_NE(exprs.growth(exprs.pow(n(2), size("n - 5 * div(n, 5)")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), size("n^2 + 3 * n - 7")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), size("n * 2^n")), logParams), Growth::superpolylog);
}

// A superpolylog value is eventually positive and above every polylog one; every other class bounds a magnitude from
// above only. So a factor of class constant may go to 0: N·(1/2)^w(N) is at most 1. A sum keeps a
// superpolylog part over parts at most polylog (3·(2^(np − 1) − 1)²), not over another growing
// one taken off.
TEST_F(ExactExprTest, GrowthSuperpolylogBoundsFromBelow) {
  const XId big = size("N");
  const XId twoN = exprs.pow(n(2), size("n"));
  EXPECT_EQ(exprs.growth(exprs.mul(big, exprs.pow(q(1, 2), exprs.width(big))), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.mul(n(3), exprs.pow(exprs.sub(exprs.pow(n(2), size("n - 1")), n(1)), n(2))), logParams),
            Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.sub(twoN, size("n")), logParams), Growth::superpolylog);      // a polylog part off
  EXPECT_EQ(exprs.growth(exprs.sub(twoN, exprs.cos(big)), logParams), Growth::superpolylog); // a bounded one
  EXPECT_EQ(exprs.growth(exprs.sub(twoN, big), logParams), Growth::uncertified);             // a growing one
  EXPECT_EQ(exprs.growth(exprs.sub(twoN, exprs.pow(n(3), size("n"))), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.sub(twoN, n(1))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.sqrt(exprs.sub(twoN, n(1))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.mul(size("n"), twoN), logParams), Growth::superpolylog);     // a positive size, n·2^n
  EXPECT_EQ(exprs.growth(exprs.mul(n(-1), twoN), logParams), Growth::uncertified);          // negative
  EXPECT_EQ(exprs.growth(exprs.mul(exprs.cos(big), twoN), logParams), Growth::uncertified); // a factor near 0
  EXPECT_EQ(exprs.growth(exprs.quotient(twoN, size("n + 1")), logParams), Growth::superpolylog);
}

// A value that reads no parameter has one value at every target size (a const's fixed by the compilation): the σ₁
// certificate's tight constant (α/lo, with τ in it).
TEST_F(ExactExprTest, ParameterFree) {
  const XId tau = exprs.scalar(value_or_fail(parse_formula(formulas, "1 / @tau")));
  const XId parametric = exprs.scalar(value_or_fail(parse_formula(formulas, "@tau * n")));
  EXPECT_TRUE(exprs.parameter_free(exprs.sqrt(n(2))));
  EXPECT_TRUE(exprs.parameter_free(exprs.mul(n(3), tau)));
  EXPECT_FALSE(exprs.parameter_free(exprs.mul(size("n"), tau)));
  EXPECT_FALSE(exprs.parameter_free(exprs.add(tau, parametric)));
  XId deep = tau; // shared nodes, each read once
  for (int k = 0; k < 200; ++k) {
    deep = exprs.add(deep, exprs.mul(deep, n(2)));
  }
  EXPECT_TRUE(exprs.parameter_free(deep));
}

// The other latent forms: each class but superpolylog bounds a magnitude from above only, so a
// quotient by a value of class constant, or a power to a negative exponent of one, can grow; a negative multiple of a
// width in an exponent shrinks; a base below −1 grows in magnitude. A fixed const divides as a constant.
TEST_F(ExactExprTest, GrowthDividesOnlyByValuesAwayFromZero) {
  const XId big = size("N");
  const XId shrinking = exprs.pow(q(1, 2), exprs.width(big)); // (1/2)^w(N), constant: at most 1
  EXPECT_EQ(exprs.growth(shrinking, logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.quotient(n(1), shrinking), logParams), Growth::uncertified); // about N
  EXPECT_EQ(exprs.growth(exprs.pow(shrinking, n(-1)), logParams), Growth::uncertified);     // about N
  EXPECT_NE(exprs.growth(exprs.pow(n(2), exprs.mul(n(-1), exprs.width(big))), logParams),
            Growth::superpolylog);                                                             // about 1/N
  EXPECT_EQ(exprs.growth(exprs.pow(n(-3), exprs.width(big)), logParams), Growth::uncertified); // |.| about N^1.58
  EXPECT_EQ(exprs.growth(exprs.pow(q(-1, 2), exprs.width(big)), logParams), Growth::constant); // |.| at most 1
  EXPECT_EQ(exprs.growth(exprs.pow(size("n + 1"), n(-1)), logParams), Growth::constant);       // at most 1
  const XId tau = exprs.scalar(value_or_fail(parse_formula(formulas, "@tau")));
  EXPECT_EQ(exprs.growth(exprs.quotient(size("n"), tau), logParams), Growth::polylog); // n/τ, τ fixed
  EXPECT_EQ(exprs.growth(exprs.quotient(big, size("n + 1")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.quotient(big, size("N")), logParams), Growth::uncertified); // two growing ones
}

// A class bounds a magnitude from above, so log keeps it only for an argument bounded below by a positive constant,
// and cos, sin and arctan are bounded only on the reals (cos and sin at a bounded argument too): log(1/2^n) and
// arccos(2^n) were constant, and the compiler called log(1/2^p)'s α bounded.
TEST_F(ExactExprTest, GrowthOfFunctionsBoundedOnTheReals) {
  const XId big = size("N");
  // a log of powers is −n·log 2 and −w(N)·log 2 by its form (ExactExprs::log_of_powers), polylog for n of log scale;
  // one of another shrinking value stays a log, uncertified
  const XId shrinking = exprs.quotient(n(1), size("2^n"));
  EXPECT_EQ(exprs.growth(exprs.log(shrinking), logParams), Growth::polylog); // −n·log 2
  EXPECT_EQ(exprs.growth(exprs.log(exprs.pow(q(1, 2), exprs.width(big))), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.log(exprs.quotient(n(1), size("2^n + 1"))), logParams), Growth::uncertified);
  const Growth negative = exprs.growth(exprs.log(exprs.quotient(n(1), size("2^N"))), logParams); // −N·log 2
  EXPECT_TRUE(negative == Growth::superpolylog || negative == Growth::uncertified); // about N: never a bound
  EXPECT_EQ(exprs.growth(exprs.log(size("n + 1")), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.log(n(3)), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.acos(size("2^n")), logParams), Growth::uncertified); // about i·n
  EXPECT_EQ(exprs.growth(exprs.acos(size("n")), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.cos(big), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.cos(exprs.mul(exprs.imag(), big)), logParams), Growth::uncertified); // cosh N
  EXPECT_EQ(exprs.growth(exprs.sin(exprs.mul(exprs.imag(), size("n"))), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.sin(exprs.add(n(3), exprs.imag())), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.atan(size("n")), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.atan(exprs.mul(exprs.imag(), exprs.sub(n(1), exprs.quotient(n(1), size("n + 1"))))),
                         logParams),
            Growth::uncertified); // near its pole at i
}

// A decimal rounded toward a side (a bound's safe end): the nearest where it is exact or on the
// right side, else its last digit moved; at every scale decimal() writes (fixed and with an exponent).
TEST_F(ExactExprTest, DecimalsRoundedTowardASide) {
  using Round = ExactExprs::Round;
  const XId third = q(1, 3);
  EXPECT_EQ(exprs.decimal(third, 10), "0.3333333333");
  EXPECT_EQ(exprs.decimal(third, 10, Round::down), "0.3333333333");
  EXPECT_EQ(exprs.decimal(third, 10, Round::up), "0.3333333334");
  EXPECT_EQ(exprs.decimal(q(2, 3), 10, Round::down), "0.6666666666"); // the nearest, ...667, is above
  EXPECT_EQ(exprs.decimal(q(2, 3), 10, Round::up), "0.6666666667");
  EXPECT_EQ(exprs.decimal(q(-1, 3), 10, Round::down), "-0.3333333334");
  EXPECT_EQ(exprs.decimal(n(2), 10, Round::up), "2.000000000"); // exact: unmoved
  EXPECT_EQ(exprs.decimal(n(2), 10, Round::down), "2.000000000");
  const XId root = exprs.sqrt(n(2)); // 1.414213562373...
  EXPECT_EQ(exprs.decimal(root, 10, Round::down), "1.414213562");
  EXPECT_EQ(exprs.decimal(root, 10, Round::up), "1.414213563");
  const XId large = exprs.mul(exprs.pow(n(10), n(30)), q(1, 3)); // 3.33...e+29
  const std::string down = exprs.decimal(large, 5, Round::down);
  const std::string up = exprs.decimal(large, 5, Round::up);
  EXPECT_NE(down, up);
  EXPECT_EQ(exprs.decimal(large, 5), down) << up; // the nearest, 3.3333e+29, is below
}

// Growth at a compilation's consts: a const is one value for the whole compilation, so with_consts puts it in and
// growth reads the rest (lo = 4·4^n·|b|, grows where b = 1); a scalar that reads a parameter stays as it is.
TEST_F(ExactExprTest, GrowthAtTheConsts) {
  const XId b = exprs.scalar(value_or_fail(parse_formula(formulas, "@b")));
  const XId lo = exprs.mul(std::vector<XId>{n(4), exprs.pow(n(4), size("n")), exprs.abs(b)});
  EXPECT_EQ(exprs.growth(lo, logParams), Growth::uncertified); // |b| may be 0 by its form
  Names one;
  one.params.emplace("n", Integer(3));
  one.consts.emplace("b", n(1));
  EXPECT_EQ(exprs.growth(value_or_fail(exprs.with_consts(lo, one)), logParams), Growth::superpolylog);
  Names zero = one;
  zero.consts["b"] = n(0);
  EXPECT_EQ(exprs.growth(value_or_fail(exprs.with_consts(lo, zero)), logParams), Growth::constant); // 0
  // scalar() makes b·n its exact operations, b's leaf times the size n: the const goes, the parameter stays
  const XId reading = exprs.scalar(value_or_fail(parse_formula(formulas, "@b * n")));
  EXPECT_EQ(value_or_fail(exprs.with_consts(reading, one)), size("n"));
}

// |c| grows as −c where c is negative by its form (a corner entry, −(σ²N² + r)): a size with every coefficient
// negative, a product with one negative number among its factors, a sum of such parts and parts at most polylog. A
// difference of growing parts stays undecided, a negative multiple of a factor that may go to 0 too; a bound on a
// magnitude holds either way.
TEST_F(ExactExprTest, GrowthOfAMagnitude) {
  const XId big = size("N");
  const XId root = exprs.sqrt(big);
  EXPECT_EQ(exprs.growth(exprs.abs(size("-N^2 - 1")), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.mul(q(-1, 25), root)), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.sub(exprs.mul(n(-3), root), n(1))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.sub(exprs.mul(n(-3), root), size("n"))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.mul(n(-1), exprs.width(big))), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.abs(size("N - N^2")), logParams), Growth::superpolylog); // its negation's leading term
  EXPECT_EQ(exprs.growth(exprs.abs(size("N - N * p")), logParams), Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.sub(exprs.sqrt(size("N - 1")), root)), logParams), Growth::uncertified);
  const XId decaying = exprs.pow(q(1, 2), exprs.width(big)); // √N·(1/2)^w(N) goes to 0
  EXPECT_EQ(exprs.growth(exprs.abs(exprs.mul(std::vector<XId>{n(-1), root, decaying})), logParams),
            Growth::uncertified);
  EXPECT_EQ(exprs.growth(exprs.mul(n(-1), root), logParams), Growth::uncertified); // −√N itself is not eventually ≥ 0
}

// A remainder lies in [0, m) only by a modulus at least 1 at every point: n − 5 is eventually, but mod(1, n − 5) is −1
// at n = 3 and mod(−3, n) is −3 at n = 0, which positive_form called at least 0.
TEST_F(ExactExprTest, ARemainderIsAtLeastZeroByAModulusAtLeastOne) {
  EXPECT_FALSE(exprs.positive_form(exprs.mod(n(1), size("n - 5"))));
  EXPECT_FALSE(exprs.positive_form(exprs.mod(n(-3), size("n"))));
  EXPECT_TRUE(exprs.positive_form(exprs.mod(n(-3), size("n + 1"))));
  EXPECT_TRUE(exprs.positive_form(exprs.mod(size("N"), size("2^n"))));
}

// positive_form's sizes, by their form only (no decider): nondecreasing in every parameter (each
// non-constant term's coefficient positive, over parameters and primes' powers), and at least 0 at the domain's
// minima (the fixture's: every parameter from 0).
TEST_F(ExactExprTest, PositiveSizesByForm) {
  EXPECT_TRUE(exprs.positive_form(size("2^n + n")));
  EXPECT_TRUE(exprs.positive_form(size("4^(n + 1)")));
  EXPECT_TRUE(exprs.positive_form(size("2^n - 1")));  // 0 at n = 0, and it grows
  EXPECT_FALSE(exprs.positive_form(size("n - 3")));   // −3 at n = 0
  EXPECT_FALSE(exprs.positive_form(size("N^2 - N"))); // a growing term below 0: not nondecreasing by its form
  EXPECT_FALSE(exprs.positive_form(size("-2 * 2^(2 * n)")));
  EXPECT_TRUE(exprs.positive_form(exprs.mul(n(3), size("N"))));
  EXPECT_FALSE(exprs.positive_form(exprs.sub(size("N"), n(1))));
}

// On a domain n ≥ 2 (L12's, a sum over Range (n − 1)), n − 1 is at least 1: (n − 1)·2^n is superpolylog, a factor
// bounded below by its value at the minimum.
TEST(ExactExprGrowth, ADomainsMinimumBoundsAFactorBelow) {
  Domain domain;
  ASSERT_TRUE(domain.require_at_least("n", Integer(2)).has_value());
  Context ctx(domain);
  Formulas formulas;
  ExactExprs exprs(ctx, formulas);
  const auto size = [&](std::string_view text) { return exprs.size(read(ctx, text, Sort::index)); };
  const std::set<std::string, std::less<>> logParams{"n"};
  EXPECT_TRUE(exprs.positive_form(size("n - 1")));
  EXPECT_FALSE(exprs.positive_form(size("n - 3")));
  EXPECT_EQ(exprs.growth(exprs.mul(size("n - 1"), exprs.sqrt(size("2^(2 * n)"))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.mul(size("n - 2"), size("2^n")), logParams), Growth::superpolylog); // 0, and grows
}

// c^(k·w(m) + …) grows as the m do, since 2^w(m) < 2·m: a load of 2^w(n) values over n sites is
// polylog in N where n is in an exponent of N; 2^w(N) over a size N is not, nor is 2^(w(n) + w(2^n)).
TEST_F(ExactExprTest, GrowthOfAPowerOfWidths) {
  const XId wn = exprs.width(size("n"));
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), wn), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(3), exprs.add(exprs.mul(n(2), wn), n(1))), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.add(wn, exprs.width(size("n^2")))), logParams), Growth::polylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.add(wn, exprs.width(size("2^n")))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.add(wn, exprs.width(size("N")))), logParams), Growth::superpolylog);
  EXPECT_EQ(exprs.growth(exprs.pow(n(2), exprs.mul(wn, wn)), logParams), Growth::uncertified); // n^(log n)
  EXPECT_EQ(exprs.growth(exprs.pow(size("n"), wn), logParams), Growth::uncertified);           // a growing base
}

// Growth reads each node once: c ← max(c, c + 1) nested 200 deep is a DAG of 400 nodes and a tree of 2^200:
// Its QASM text's check reads each once too (the text itself is the tree's). A size's polynomials
// too: a remainder taken 64 times, a_k = a_(k−1) mod (100 − k), reads every earlier quotient again, so a walk without
// the memo, once a path, would visit 2^64 sizes.
TEST_F(ExactExprTest, GrowthOfSharedNodes) {
  const std::set<std::string, std::less<>> logParams{"n"};
  XId c = size("n");
  for (int k = 0; k < 200; ++k) {
    c = exprs.max(c, exprs.add(c, n(1)));
  }
  EXPECT_EQ(exprs.growth(c, logParams), Growth::polylog);
  PolyId a = read(ctx, "a", Sort::index);
  for (std::int64_t k = 0; k < 64; ++k) {
    const PolyId m = ctx.constant(Rational(100 - k));
    const std::array args = {a, m};
    const PolyId quotient = value_or_fail(ctx.opaque(OpaqueOp::div, args));
    a = value_or_fail(ctx.sub(a, value_or_fail(ctx.mul(m, quotient))));
  }
  EXPECT_EQ(exprs.growth(exprs.popcount(exprs.size(a)), logParams), Growth::polylog);
  // a text of a DAG's sharing is refused past the text budget rather than printed: 2^200 nodes
  XId e = exprs.pi();
  for (int k = 0; k < 200; ++k) {
    e = exprs.add(e, exprs.exp(e));
  }
  EXPECT_LT(exprs.text_size(e).dag, 1000U);                 // counted on the graph
  EXPECT_TRUE(exprs.text_size(e).tree.exceeds(UINT64_MAX)); // past every budget: the count stops past 2^64 - 1
  EXPECT_TRUE(exprs.text(e).starts_with("<not printed")) << exprs.text(e).substr(0, 80);
}

// The shared text: a
// node two read is named once, the rest inline, so a tree of 2^200 nodes prints in the graph's size: its edges (a sum
// is flattened, so the chain above has some k² of them, and its text as many).
TEST_F(ExactExprTest, SharedTextNamesWhatTwoRead) {
  XId e = exprs.pi();
  for (int k = 0; k < 200; ++k) {
    e = exprs.sqrt(exprs.add(e, exprs.exp(e)));
  }
  EXPECT_TRUE(exprs.text_size(e).tree.exceeds(UINT64_MAX)); // the tree: 2^200, past every budget
  const ExactExprs::SharedText levels = exprs.shared_text(std::vector<XId>{e});
  ASSERT_EQ(levels.roots.size(), 1U);
  EXPECT_EQ(levels.definitions.size(), 199U); // every level but the last read twice, by its sum and its exp; π a leaf
  std::size_t chars = levels.roots.front().size();
  for (const auto &[name, text] : levels.definitions) {
    chars += text.size();
    EXPECT_FALSE(text.contains("<not printed")) << name;
  }
  EXPECT_LT(chars, 200U * 40);
  // a radical two angles share, defined once; a root given twice named, both reading it; numbers never named
  const XId radical = exprs.sqrt(exprs.add(n(15), exprs.sqrt(n(221))));
  const XId a = exprs.mul(n(2), exprs.acos(exprs.quotient(n(1), radical)));
  const XId b = exprs.add(radical, n(1));
  const ExactExprs::SharedText two = exprs.shared_text(std::vector<XId>{a, b, a, n(7)});
  ASSERT_EQ(two.definitions.size(), 2U);
  EXPECT_EQ(two.definitions[0], (std::pair<std::string, std::string>{"#1", "sqrt(15 + sqrt(221))"}));
  EXPECT_EQ(two.definitions[1].first, "#2");
  EXPECT_EQ(two.definitions[1].second, "2 * arccos(1 / #1)");
  EXPECT_EQ(two.roots, (std::vector<std::string>{"#2", "1 + #1", "#2", "7"}));
  // a value with no shared part reads as its own text
  EXPECT_EQ(exprs.shared_text(std::vector<XId>{b}).roots.front(), exprs.text(b));
}

// readable_text is the shorter spelling: the tree where nothing is shared or the names would not pay, the shared
// spelling where the tree repeats what several places read. A value built by k compositions that each read the last
// twice has a tree of 2^k nodes and a graph of k: its readable text grows with k, never as the tree, and is never the
// text budget's marker while the graph is within the budget.
TEST_F(ExactExprTest, ReadableTextIsTheShorterOfTheTreeAndTheSharedSpelling) {
  const XId plain = exprs.add(exprs.sqrt(n(2)), exprs.mul(n(3), exprs.pi()));
  EXPECT_EQ(readable_text(exprs, plain), exprs.text(plain)); // nothing shared
  const XId radical = exprs.sqrt(exprs.add(n(15), exprs.sqrt(n(221))));
  const XId twice = exprs.mul(exprs.add(radical, n(1)), exprs.exp(radical));
  // the radical named once would cost more text than writing it twice saves nodes: whichever is the shorter is taken,
  // and it is one of the two spellings
  const std::string taken = readable_text(exprs, twice);
  EXPECT_TRUE(taken == exprs.text(twice) || taken == *exact_shared_text(exprs, twice)) << taken;
  std::vector<std::size_t> lengths;
  for (const int levels : {20, 40, 80}) {
    XId e = exprs.pi();
    for (int k = 0; k < levels; ++k) {
      e = exprs.sqrt(exprs.add(e, exprs.exp(e)));
    }
    const std::string text = readable_text(exprs, e);
    EXPECT_FALSE(text.contains("<not printed")) << levels;
    EXPECT_EQ(text, *exact_shared_text(exprs, e)) << levels; // the tree is 2^levels nodes: the shared spelling
    lengths.push_back(text.size());
  }
  // twice the levels, about twice the text (each level one more definition of a bounded size)
  EXPECT_LT(lengths[1], 3 * lengths[0]);
  EXPECT_LT(lengths[2], 3 * lengths[1]);
}

// pow_open: a power whose number would pass the finest enclosure's bits stays open, its value its enclosure's (a
// circuit's angle); below them the number pow builds; 0, 1 and −1 their value; a
// negative base's power ± its magnitude's, so that an even power's sign is its form's.
TEST_F(ExactExprTest, AnOpenPowerPastTheEnclosuresBits) {
  const XId wide = exprs.number(Rational(power2(20)));
  const XId small = exprs.pow_open(q(1, 2), n(10));
  EXPECT_EQ(small, q(1, 1024));
  const XId open = exprs.pow_open(q(1, 2), wide); // 2^(−2^20): a number of 2^20 bits
  EXPECT_FALSE(exprs.rational(open).has_value());
  EXPECT_EQ(exprs.less(n(0), open), Truth::yes);
  EXPECT_EQ(exprs.less(open, exprs.pow_open(q(1, 2), n(2000))), Truth::yes);
  EXPECT_LT(exprs.text(open).size(), 40U) << exprs.text(open);
  EXPECT_EQ(exprs.pow_open(n(1), wide), n(1));
  EXPECT_EQ(exprs.pow_open(n(-1), exprs.number(Rational(power2(20) + Integer(1)))), n(-1));
  EXPECT_EQ(exprs.pow_open(n(0), wide), n(0));
  const XId even = exprs.pow_open(n(-3), wide);
  EXPECT_EQ(even, exprs.pow_open(n(3), wide));
  EXPECT_EQ(exprs.quotient(even, exprs.abs(even)), n(1));
  const XId odd = exprs.pow_open(n(-3), exprs.number(Rational(power2(20) + Integer(1))));
  EXPECT_EQ(odd, exprs.neg(exprs.pow_open(n(3), exprs.number(Rational(power2(20) + Integer(1))))));
  EXPECT_EQ(exprs.less(odd, n(0)), Truth::yes);
  const std::optional<double> d = exprs.nearest(exprs.acos(open));
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(*d, std::numbers::pi / 2);
}

TEST_F(ExactExprTest, OpenMultiplicationKeepsSuccessiveRationalPowersCompact) {
  // far enough past the bits written out that each interval below holds many steps: a step's rounding (settle_work)
  // is then small beside a multiplication's work, which here is a few operations
  const auto last = static_cast<std::int64_t>(exprs.open_power_bits() * 32);
  for (const auto base : {q(1, 2), q(1, 3), q(2, 3), q(-2, 3), n(3)}) {
    XId product = n(1);
    std::uint64_t before = 0, middle = 0;
    for (std::int64_t exponent = 1; exponent <= last; ++exponent) {
      product = exprs.mul_open(product, base);
      if (exponent == last / 4) {
        ctx.settle_work();
        before = ctx.work_spent();
      } else if (exponent == last / 2) {
        ctx.settle_work();
        middle = ctx.work_spent();
      }
      if (exponent == last - 1) {
        EXPECT_EQ(product, exprs.pow_open(base, n(exponent)));
      }
      if (exponent <= 3) {
        EXPECT_EQ(product, exprs.pow(base, n(exponent)));
      }
    }
    ctx.settle_work();
    // Compare consecutive upper-half intervals. The second has twice the multiplications.
    EXPECT_LE(ctx.work_spent() - middle, 2.2 * static_cast<double>(middle - before));
    EXPECT_EQ(product, exprs.pow_open(base, n(last)));
    EXPECT_FALSE(exprs.rational(product)) << exprs.text(base);
    EXPECT_EQ(exprs.equals(product, exprs.pow(base, n(last))), Truth::yes) << exprs.text(base);
  }
}

TEST_F(ExactExprTest, OpenMultiplicationKeepsTheCoefficientOfARepeatedPower) {
  const auto last = static_cast<std::int64_t>(exprs.open_power_bits() * 4);
  for (const auto [coefficient, base] :
       {std::pair{n(2), q(1, 3)}, std::pair{q(-7, 5), q(2, 3)}, std::pair{q(5, 7), n(3)}, std::pair{q(-2, 5), q(2, 3)},
        std::pair{q(5, 3), q(2, 3)}}) {
    XId product = coefficient;
    std::uint64_t before = 0, middle = 0;
    for (std::int64_t exponent = 1; exponent <= last; ++exponent) {
      product = exprs.mul_open(product, base);
      if (exponent == last / 4) {
        before = ctx.nodes_held();
      } else if (exponent == last / 2) {
        middle = ctx.nodes_held();
      }
    }
    EXPECT_LE(ctx.nodes_held() - middle, 2.2 * static_cast<double>(middle - before));
    EXPECT_FALSE(exprs.rational(product));
    const XId expected = exprs.mul(coefficient, exprs.pow(base, n(last)));
    EXPECT_EQ(exprs.equals(product, expected), Truth::yes);
  }
}

// A power past the bits budget, read by its exponent: its trailing zeros (two_adic), its 2-adic unit mod 2^w, and
// [e ≥ 1] decided (the phase diagonal's lemma at 2^N·i, N = 2^25 and 2^100: "no values", a count reading the power);
// a sum's valuation where its least terms cancel; 0 and an opaque value none.
TEST_F(ExactExprTest, APowerPastTheBitsBudgetIsReadTwoAdically) {
  for (const Integer &k : {power2(25), power2(40), power2(100)}) {
    const XId big = exprs.pow(n(2), exprs.number(Rational(k)));
    ASSERT_FALSE(exprs.rational(big).has_value());
    EXPECT_EQ(exprs.tz(big), exprs.number(Rational(k))) << k.text();
    EXPECT_EQ(exprs.positive(exprs.abs(big)), n(1)) << k.text();
    EXPECT_EQ(exprs.positive(exprs.neg(big)), n(0)) << k.text();
    const XId odd = exprs.mul(n(3), exprs.pow(n(5), exprs.number(Rational(k)))); // 3·5^k: 3·5^k mod 2^8
    const std::optional<ExactExprs::TwoAdic> r = exprs.two_adic(exprs.mul(odd, big), 8);
    ASSERT_TRUE(r.has_value()) << k.text();
    EXPECT_EQ(r->valuation, k);
    EXPECT_EQ(r->unit, Integer(3)) << k.text(); // 5^k ≡ 1 mod 2^8: 5's order there, 2^6, divides k
  }
  // 2^k + 2^k·3 = 2^(k + 2): the least terms tie and cancel to a higher valuation; 2^k − 2^k is 0 by its form
  const XId big = exprs.pow(n(2), exprs.number(Rational(power2(30))));
  const std::optional<ExactExprs::TwoAdic> tie = exprs.two_adic(
      exprs.add(big, exprs.mul(big, exprs.pow(n(3), exprs.number(Rational(power2(30) + Integer(1)))))), 4);
  ASSERT_TRUE(tie.has_value());
  EXPECT_EQ(tie->valuation, power2(30) + Integer(2)); // 1 + 3^odd ≡ 4 mod 8
  EXPECT_FALSE(exprs.two_adic(n(0), 4).has_value());
  EXPECT_FALSE(exprs.two_adic(exprs.pi(), 4).has_value());
  const std::optional<ExactExprs::TwoAdic> fraction = exprs.two_adic(q(12, 5), 3); // 2^2·3/5, 3/5 ≡ 3·5 ≡ 7 mod 8
  ASSERT_TRUE(fraction.has_value());
  EXPECT_EQ(fraction->valuation, Integer(2));
  EXPECT_EQ(fraction->unit, Integer(7));
}

// A defined value (ExactExprs::defined): closed and real at numbers, kept as written (no number, its text the name and
// arguments), every decision its enclosure's: ordered against numbers its ball excludes, its equality with 1/3 (inside
// every ball) undecided; open at an argument with no value; and no ball where the host gives none.
TEST_F(ExactExprTest, ADefinedValueIsDecidedByItsEnclosure) {
  const std::uint32_t third = exprs.defined("third", [](std::span<const Integer> args, long bits) {
    return args[0] == Integer(3) ? std::optional(RealBall::of(*Rational::fraction(Integer(1), Integer(3)), bits))
                                 : std::nullopt;
  });
  const XId at = n(3);
  const XId v = value_or_fail(exprs.call(third, std::span(&at, 1)));
  EXPECT_FALSE(exprs.rational(v).has_value());
  EXPECT_TRUE(exprs.closed(v));
  EXPECT_EQ(exprs.text(v), "third(3)");
  EXPECT_EQ(exprs.less(v, q(1, 2)), Truth::yes);
  EXPECT_EQ(exprs.less(q(1, 4), v), Truth::yes);
  EXPECT_EQ(exprs.is_zero(exprs.sub(v, q(1, 3))), Truth::unknown);
  EXPECT_EQ(exprs.nearest(v), std::optional(1.0 / 3.0));
  EXPECT_EQ(exprs.call(third, std::span(&at, 1)), v); // one node for one value
  const XId open = size("N");
  EXPECT_FALSE(exprs.closed(value_or_fail(exprs.call(third, std::span(&open, 1)))));
  const XId other = n(5);
  EXPECT_FALSE(exprs.real_ball(value_or_fail(exprs.call(third, std::span(&other, 1)))).has_value());
  EXPECT_EQ(exprs.defined("third", [](std::span<const Integer>, long) { return std::optional<RealBall>(); }),
            third); // the first registration of a name stands
  EXPECT_EQ(exprs.registered("third"), std::optional(third));
}

// A power's sign by its form: (−q)^k = ±q^k at an integer k, folded or open alike, so (−3)^k / |(−3)^k| is ±1 as
// written; |x^k| = |x|^k at any integer k, a symbolic one too ((−3/2)^N's α is (3/2)^N, its growth read); an index
// power at a target kept open past the bits budget (2^(2^N) at N = 24 and 100 stays open).
TEST_F(ExactExprTest, APowersSignAndModulusByItsForm) {
  const XId wide = exprs.number(Rational(power2(30)));
  const XId even = exprs.pow(n(-3), wide);
  EXPECT_EQ(even, exprs.pow(n(3), wide));
  EXPECT_EQ(exprs.quotient(even, exprs.abs(even)), n(1));
  const XId oddK = exprs.number(Rational(power2(30) + Integer(1)));
  EXPECT_EQ(exprs.pow(n(-3), oddK), exprs.neg(exprs.pow(n(3), oddK)));
  EXPECT_EQ(exprs.pow(n(-3), n(3)), n(-27)); // folded
  EXPECT_EQ(exprs.pow(q(-1, 2), n(2)), q(1, 4));
  const XId symbolic = exprs.pow(q(-3, 2), size("N"));
  EXPECT_EQ(exprs.abs(symbolic), exprs.pow(q(3, 2), size("N")));
  for (const std::string at : {"24", "100"}) { // 2^(2^24) and 2^(2^100)
    Names names;
    names.params.emplace("N", *Integer::from_decimal(at));
    const std::expected<XId, Error> v = exprs.at(size("2^(2^N)"), names);
    ASSERT_TRUE(v.has_value()) << at << ": " << v.error().message;
    EXPECT_FALSE(exprs.rational(*v).has_value()) << at;
    EXPECT_EQ(exprs.less(n(1), *v), Truth::yes) << at;
  }
}

// fourier_success(K) is built in: every ExactExprs has it, and a rotation that reads it is read back from its text, in
// a fresh ExactExprs too, as the circuit dialect parses an angle; a name nothing registered is not read.
TEST_F(ExactExprTest, ABuiltInDefinedValueReadsBack) {
  const std::optional<std::uint32_t> f = exprs.registered("fourier_success");
  ASSERT_TRUE(f.has_value());
  const XId at = n(5);
  const XId p = value_or_fail(exprs.call(*f, std::span(&at, 1)));
  const XId angle = exprs.mul(n(2), exprs.acos(exprs.sqrt(exprs.sub(n(1), exprs.quotient(n(1), exprs.mul(n(4), p))))));
  const std::expected<XId, Error> back = exprs.parse(exprs.text(angle));
  ASSERT_TRUE(back.has_value()) << back.error().message;
  EXPECT_EQ(*back, angle);
  Context other;
  Formulas otherFormulas;
  ExactExprs fresh(other, otherFormulas);
  const std::expected<XId, Error> read = fresh.parse(exprs.text(angle));
  ASSERT_TRUE(read.has_value()) << read.error().message;
  EXPECT_EQ(fresh.nearest(*read), exprs.nearest(angle));
  EXPECT_FALSE(fresh.parse("nothing_here(3)").has_value());
}

// A product holds a base once (ExactPowers.cpp): b·b·b is b³ and b²·b³ is b⁵; x·x^(−1) stays two factors where x may
// be 0 (at x = 0 it is 0·0, not 1); √(b²) is b or −b by b's sign, and stays a root where the sign is open; a power is
// read as its base where growth asks whether a denominator is away from 0 (bounded_away, bounded_below), so 1/(n + π)²
// is bounded as 1/(n + π) is; and the text of a size times itself reads back to its value.
TEST_F(ExactExprTest, AProductHoldsEachBaseOnce) {
  const XId b = exprs.add(exprs.pi(), n(1));
  EXPECT_EQ(exprs.mul(std::vector<XId>{b, b, b}), exprs.pow(b, n(3)));
  EXPECT_EQ(exprs.mul(exprs.pow(b, n(2)), exprs.pow(b, n(3))), exprs.pow(b, n(5)));
  const XId maybeZero = size("n - 3");
  const XId product = exprs.mul(maybeZero, exprs.pow(maybeZero, n(-1)));
  EXPECT_EQ(exprs.node(product).op, XOp::mul) << exprs.text(product);
  const XId negative = exprs.sub(n(1), exprs.pi());
  EXPECT_EQ(exprs.sqrt(exprs.pow(negative, n(2))), exprs.sub(exprs.pi(), n(1)));
  EXPECT_EQ(exprs.sqrt(exprs.mul(negative, negative)), exprs.sub(exprs.pi(), n(1)));
  EXPECT_EQ(exprs.sqrt(exprs.pow(negative, n(6))), exprs.pow(exprs.sub(exprs.pi(), n(1)), n(3)));
  const XId complex = exprs.add(n(1), exprs.imag()); // √((1 + i)²) is 1 + i: neither sign of a real base
  EXPECT_NE(exprs.sqrt(exprs.pow(complex, n(2))), exprs.neg(complex));
  EXPECT_NE(exprs.equals(exprs.sqrt(exprs.pow(complex, n(2))), complex), Truth::no);
  EXPECT_EQ(exprs.node(exprs.sqrt(exprs.pow(maybeZero, n(2)))).op, XOp::sqrt); // a sign the domain leaves open
  const XId grows = exprs.add(size("n"), exprs.pi());
  const XId squared = exprs.pow(grows, n(2));
  ASSERT_EQ(exprs.node(squared).op, XOp::pow) << exprs.text(squared);
  EXPECT_EQ(exprs.growth(exprs.quotient(n(1), grows), logParams), Growth::constant);
  EXPECT_EQ(exprs.growth(exprs.quotient(n(1), squared), logParams), Growth::constant) << exprs.text(squared);
  EXPECT_EQ(exprs.growth(exprs.log(squared), logParams), exprs.growth(exprs.log(grows), logParams));
  const XId twice = exprs.mul(size("2^n"), size("2^n"));
  const XId back = exprs.size(read(ctx, exprs.text(twice), Sort::index));
  for (const std::int64_t at : {1, 3, 5}) {
    EXPECT_EQ(count(back, at), count(twice, at)) << exprs.text(twice);
  }
}

// A number's open power is a number to a product (ExactPowers.cpp): it merges with its base's open powers, as numbers
// fold (3^1000·3^1000 is 3^2000, and √ of it is 3^1000, never its digits), and with no other power of its base, as
// 2·2^n stays: 2^(−K)·2^n is two factors at K = 2^100, so that at n = 7 it is 128·2^(−K) whichever is read first. A
// number stays beside a power, so like terms collect (3·2^n + 4·2^n is 7·2^n), and beside a fraction's root
// (−6·2^(1/3)).
TEST_F(ExactExprTest, AnOpenPowerOfANumberIsANumberToTheProduct) {
  const XId three = exprs.pow_open(n(3), n(1000));
  ASSERT_EQ(exprs.node(three).op, XOp::pow);
  EXPECT_EQ(exprs.mul(three, three), exprs.pow_open(n(3), n(2000)));
  EXPECT_EQ(exprs.sqrt(exprs.mul(three, three)), three);
  const XId tiny = exprs.pow_open(n(2), exprs.number(Rational(-power2(100))));
  ASSERT_EQ(exprs.node(tiny).op, XOp::pow);
  const XId twoToN = exprs.pow(n(2), size("n"));
  const XId product = exprs.mul(tiny, twoToN);
  ASSERT_EQ(exprs.node(product).op, XOp::mul) << exprs.text(product);
  EXPECT_EQ(exprs.node(product).args.size(), 2U) << exprs.text(product);
  EXPECT_EQ(exprs.node(exprs.mul(tiny, exprs.pow(n(2), n(7)))).args, (std::vector<XId>{n(128), tiny}));
  const XId sum = exprs.add(exprs.mul(n(3), twoToN), exprs.mul(n(4), twoToN));
  EXPECT_EQ(sum, exprs.mul(n(7), twoToN)) << exprs.text(sum);
  const XId root = exprs.pow(n(2), q(1, 3));
  const XId withNumber = exprs.mul(n(-6), root);
  ASSERT_EQ(exprs.node(withNumber).op, XOp::mul);
  EXPECT_EQ(exprs.node(withNumber).args, (std::vector<XId>{n(-6), root}));
}

// A single term's power is its factors' powers, never a kept power of it: (3·(2^n + 1)^200000)^20000000 reads as
// 3^20000000·pow(2^n + 1, 200000)^20000000, one term of two factors (the inner power kept, past value_size's terms).
// So a power the polynomials keep has a base of two terms or more, and size() reads one kept power, from its base.
TEST_F(ExactExprTest, ASingleTermsPowerIsItsFactorsPowers) {
  const PolyId p = value_or_fail(
      canonical(ctx, formulas, value_or_fail(parse_formula(formulas, "(3 * (2^n + 1)^200000)^20000000"))));
  ASSERT_EQ(ctx.terms(p).size(), 1U) << ctx.text(p);
  const std::span<const Factor> factors = ctx.factors(ctx.terms(p).front().monomial);
  ASSERT_EQ(factors.size(), 2U) << ctx.text(p);
  const auto kept = std::ranges::find_if(factors, [&](const Factor &factor) {
    return ctx.data(factor.symbol).kind == SymbolKind::opaque && ctx.data(factor.symbol).op == OpaqueOp::pow;
  });
  ASSERT_NE(kept, factors.end()) << ctx.text(p);
  EXPECT_EQ(kept->exponent, 20000000U) << ctx.text(p);
  const XId got = exprs.size(p);
  EXPECT_EQ(exprs.node(got).op, XOp::size) << exprs.text(got);
}

// A sum that is 0 but not folded has no valuation: its residues are 0 at every width, which two_adic widens until the
// bits budget or the work stops it, at Budget::number_bits = 2^64 − 1 too.
TEST(ExactTwoAdic, AZeroSumUnfoldedEndsAtAnyBitsBudget) {
  Context wide(Domain(), Budget{.compilation_steps = 1'000'000, .number_bits = knob(Knob::number_bits).maximum});
  Formulas f;
  ExactExprs x(wide, f);
  const XId k = x.number(Rational(power2(70)));
  const XId zero = x.add(x.mul(x.number(Rational(2)), x.pow(x.number(Rational(2)), k)),
                         x.neg(x.pow(x.number(Rational(2)), x.add(k, x.number(Rational(1))))));
  EXPECT_FALSE(x.rational(zero).has_value());
  EXPECT_FALSE(x.two_adic(zero, 4).has_value());
}

// Two forms of one open value compare by their forms, whatever the exponent (ExactDecide.cpp, less: the expansion in
// 1/2 before any procedure that builds the numbers): (2^N − 1)² is neither below nor above 1 − 2^(N + 1) + 2^(2N), at
// N = 2^12 as at N = 2^100, arg(2^N − 1) is 0 by its sign, their quotient is 1 (the series in 1/2 divides exactly)
// and (2^(2N) − 1) mod 2^N is 2^N − 1. Comparing them through 2^N's digits takes work linear in N, refused past the
// bits budget.
TEST(ExactOpenForms, TwoFormsOfOneOpenValueCompareByTheirForms) {
  std::vector<std::uint64_t> work;
  for (const std::uint64_t bits : {12U, 20U, 40U, 100U}) {
    Context c;
    Formulas f;
    ExactExprs x(c, f);
    const auto two = [&](const Integer &k) { return x.pow_open(x.number(Rational(2)), x.number(Rational(k))); };
    const Integer big = power2(bits);
    const XId less1 = x.sub(two(big), x.number(Rational(1)));
    const XId compact = x.pow(less1, x.number(Rational(2)));
    const XId expanded =
        x.add(std::vector<XId>{x.number(Rational(1)), x.neg(two(big + Integer(1))), two(big * Integer(2))});
    EXPECT_EQ(x.less(compact, expanded), Truth::no) << bits;
    EXPECT_EQ(x.less(expanded, compact), Truth::no) << bits;
    EXPECT_EQ(x.arg(less1), x.number(Rational(0))) << bits;
    EXPECT_EQ(x.is_zero(x.sub(x.quotient(expanded, compact), x.number(Rational(1)))), Truth::yes) << bits;
    EXPECT_EQ(x.mod(x.sub(two(big * Integer(2)), x.number(Rational(1))), two(big)), less1) << bits;
    work.push_back(c.work_spent());
  }
  EXPECT_LE(work.back(), 2 * work.front()); // flat in N: through N's digits it would be 2^88 times the work at 2^12
}

// What reads an open power reads its form, never its digits, at the same work whatever the exponent: the formal
// expansion keeps a number's open power an indeterminate ((2^N − 1)(2^N + 1) is 2^(2N) − 1 by expansion, its 2^N·2^N
// merged), a size's sum over a constant range is its body at each index (isum[2] of (2^(2N) − 1) div 2^(N·k) is
// 2^(2N) + 2^N − 2, where the evaluator would build 2^(2N)'s digits), and a floor division by an open power lowers each
// power ((2^(2N) − 1) div 2^N is 2^N − 1). Reading all three through 2^N's digits is what the forms avoid.
TEST(ExactOpenForms, AnOpenPowerIsReadByItsForm) {
  std::vector<std::uint64_t> work;
  for (const std::uint64_t bits : {12U, 40U, 100U}) {
    Context c;
    Formulas f;
    ExactExprs x(c, f);
    const auto two = [&](const Integer &k) { return x.pow_open(x.number(Rational(2)), x.number(Rational(k))); };
    const Integer big = power2(bits);
    const XId one = x.number(Rational(1));
    const XId product = x.mul(x.sub(two(big), one), x.add(two(big), one));
    EXPECT_EQ(x.equals(product, x.sub(two(big * Integer(2)), one)), Truth::yes) << bits;
    Names names;
    names.params.emplace("N", big);
    const auto at = [&](std::string_view text) {
      return value_or_fail(x.at(x.size(read(c, text, Sort::index)), names, Powers::open));
    };
    const XId sum = at("isum[2](div(2^(2 * N) - 1, 2^(N * $1)))");
    EXPECT_FALSE(x.rational(sum).has_value()) << bits;
    EXPECT_EQ(x.is_zero(x.sub(sum, x.add(std::vector<XId>{two(big * Integer(2)), two(big), x.number(Rational(-2))}))),
              Truth::yes)
        << x.text(sum);
    const XId lowered = at("div(2^(2 * N) - 1, 2^N)");
    EXPECT_EQ(x.is_zero(x.sub(lowered, x.sub(two(big), one))), Truth::yes) << x.text(lowered);
    work.push_back(c.work_spent());
  }
  EXPECT_LE(work.back(), 2 * work.front()); // flat in N: through N's digits it would be 2^88 times the work at 2^12
}

// A quotient whose exact division would take more terms than the expansion's order is read by its inverse's
// truncated series (Small::divided): (2^N − 1) / (2^K − 1) has N / K terms, and 2^(N − K) is below it by the next one
// (the long division spent the whole meter, 40 s, at N = 2^40 and K = 5000).
TEST(ExactOpenForms, ALongQuotientIsReadByItsLeadingTerms) {
  std::vector<std::uint64_t> work;
  for (const std::uint64_t bits : {20U, 40U, 100U}) {
    Context c;
    Formulas f;
    ExactExprs x(c, f);
    const auto two = [&](const Integer &k) { return x.pow_open(x.number(Rational(2)), x.number(Rational(k))); };
    const Integer big = power2(bits);
    const Integer k(5000);
    const XId one = x.number(Rational(1));
    const XId q = x.quotient(x.sub(two(big), one), x.sub(two(k), one));
    EXPECT_EQ(x.less(two(big - k), q), Truth::yes) << bits;
    work.push_back(c.work_spent());
  }
  EXPECT_LE(work.back(), 2 * work.front()) << work.front() << " " << work.back(); // flat in N, not N / K terms
}

// A value 0 by an identity its forms do not show is never read as nonzero, and a division by it is 0 or undecided
// (a / 0 = 0). The family: √2·2^N − 2·√2·2^(N − 1), √(2^(2N + 1)) − √2·2^N, the first times 1 + π, √8 − 2√2,
// √2·√3 − √6, 2^N·3^N − 6^N and (2^N)² − 4^N (open powers of other bases). Each h through every reader: h = 0 is not
// "no", neither h < 0 nor 0 < h is "yes", h / h, 1/h, √h, h², h·(1 + π) and 3h / h are not decided nonzero, h / h is
// not 1 and z·(5/z) for z = h / h is not 5; and h + 2^(−N), which is above 0, is not decided 0 or not positive. (24
// Nov: the series' exact division took the divisor's first term for its lead, so h / h was 1, z·(5/z) was built as 5
// and the certificate printed lo = 5 for the zero matrix; a series has no canonical zero: √2·2^N and 2·√2·2^(N − 1)
// stay two terms.)
TEST(ExactOpenForms, AHiddenZeroIsNeverReadAsNonzero) {
  for (const std::uint64_t bits : {40U, 64U, 100U}) {
    for (std::size_t which = 0; which < 7; ++which) {
      Context c;
      Formulas f;
      ExactExprs x(c, f);
      const auto two = [&](const Integer &k) { return x.pow_open(x.number(Rational(2)), x.number(Rational(k))); };
      const auto power = [&](std::int64_t b, const Integer &k) {
        return x.pow_open(x.number(Rational(b)), x.number(Rational(k)));
      };
      const Integer big = power2(bits);
      const XId zero = x.number(Rational(0));
      const XId one = x.number(Rational(1));
      const XId root2 = x.sqrt(x.number(Rational(2)));
      const XId first =
          x.sub(x.mul(root2, two(big)), x.mul(std::vector<XId>{x.number(Rational(2)), root2, two(big - Integer(1))}));
      const std::array<XId, 7> family{first,
                                      x.sub(x.sqrt(two(big * Integer(2) + Integer(1))), x.mul(root2, two(big))),
                                      x.mul(first, x.add(x.pi(), one)),
                                      x.sub(x.sqrt(x.number(Rational(8))), x.mul(x.number(Rational(2)), root2)),
                                      x.sub(x.mul(root2, x.sqrt(x.number(Rational(3)))), x.sqrt(x.number(Rational(6)))),
                                      x.sub(x.mul(power(2, big), power(3, big)), power(6, big)),
                                      x.sub(x.pow(two(big), x.number(Rational(2))), power(4, big))};
      const XId h = family.at(which);
      const XId q = x.quotient(h, h);
      const std::string label = std::to_string(bits) + " " + std::to_string(which) + " " + x.text(h).substr(0, 80);
      EXPECT_NE(x.is_zero(h), Truth::no) << label;
      EXPECT_NE(x.less(h, zero), Truth::yes) << label;
      EXPECT_NE(x.less(zero, h), Truth::yes) << label;
      for (const XId reader : {q, x.quotient(one, h), x.sqrt(h), x.pow(h, x.number(Rational(2))),
                               x.mul(h, x.add(x.pi(), one)), x.quotient(x.mul(x.number(Rational(3)), h), h)}) {
        EXPECT_NE(x.is_zero(reader), Truth::no) << label << " | " << x.text(reader).substr(0, 80);
      }
      EXPECT_NE(x.equals(q, one), Truth::yes) << label;
      const XId five = x.mul(q, x.quotient(x.number(Rational(5)), q));
      EXPECT_NE(five, x.number(Rational(5))) << label;
      EXPECT_NE(x.equals(five, x.number(Rational(5))), Truth::yes) << label;
      // the package's other readers, h inside each: the x·(u/x) cancellation with u a sum (h·((1 + π)/h) is 0),
      // the floor division's rule for a value modulo an open power (h mod 2^N is 0), the formal expansion's open power
      // (h·2^N is 0). size_at's sum reading takes a size, a polynomial in the parameters, which holds no root.
      EXPECT_NE(x.is_zero(x.mul(h, x.quotient(x.add(x.pi(), one), h))), Truth::no) << label;
      EXPECT_NE(x.is_zero(x.mod(h, two(big))), Truth::no) << label;
      EXPECT_NE(x.equals(x.mul(h, two(big)), zero), Truth::no) << label;
      const XId tiny = x.add(h, two(-big));
      EXPECT_NE(x.is_zero(tiny), Truth::yes) << label;
      EXPECT_NE(x.less(zero, tiny), Truth::no) << label;
    }
  }
}

// A value whose expansion's clusters all cancel, with no rest, is 0 to every reader that takes its lead: s = h² for a
// hidden zero h of open powers of 2 (√2·2^N − 2·√2·2^(N − 1), √(2^(2N + 1)) − √2·2^N, three powers
// √2·2^N − √2·2^(N − 1) − 2·√2·2^(N − 2), and √(3·2^(2N + 2)) − 2·√3·2^N) has rational coefficients at three powers,
// which only their cluster sums to 0: (1/2)·t^(−2N − 2) − 2·t^(−2N − 1) + 2·t^(−2N) for the second. So √s, |s|,
// s^(−3), arctan s and arccos(s − 1) − π are 0 as h is, and h < √s and √s < h are false. (Taking a
// series that cancelled to its clusters for one with no lead sent the decision to h's digits, and H·I at n = 2^40
// printed a certificate cut asking for 2·10^10 decision steps.)
TEST(ExactOpenForms, AValueWhoseClustersAllCancelIsZeroToEveryReader) {
  for (const std::uint64_t bits : {40U, 64U, 100U}) {
    for (std::size_t which = 0; which < 4; ++which) {
      Context c;
      Formulas f;
      ExactExprs x(c, f);
      const auto two = [&](const Integer &k) { return x.pow_open(x.number(Rational(2)), x.number(Rational(k))); };
      const Integer big = power2(bits);
      const XId one = x.number(Rational(1));
      const XId root2 = x.sqrt(x.number(Rational(2)));
      const auto times = [&](std::int64_t k, const Integer &e) {
        return x.mul(std::vector<XId>{x.number(Rational(k)), root2, two(e)});
      };
      const std::array<XId, 4> family{
          x.sub(times(1, big), times(2, big - Integer(1))),
          x.sub(x.sqrt(two(big * Integer(2) + Integer(1))), times(1, big)),
          x.sub(x.sub(times(1, big), times(1, big - Integer(1))), times(2, big - Integer(2))),
          x.sub(x.sqrt(x.mul(x.number(Rational(3)), two(big * Integer(2) + Integer(2)))),
                x.mul(std::vector<XId>{x.number(Rational(2)), x.sqrt(x.number(Rational(3))), two(big)}))};
      const XId h = family.at(which);
      const XId s = x.mul(h, h);
      const std::string label = std::to_string(bits) + " " + std::to_string(which) + " " + x.text(h).substr(0, 80);
      for (const XId reader : {x.sqrt(s), x.abs(s), x.pow(s, x.number(Rational(-3))), x.atan(s)}) {
        EXPECT_EQ(x.is_zero(x.sub(reader, h)), Truth::yes) << label << " | " << x.text(reader).substr(0, 80);
      }
      EXPECT_EQ(x.is_zero(x.sub(x.acos(x.sub(s, one)), x.pi())), Truth::yes) << label;
      EXPECT_EQ(x.less(h, x.sqrt(s)), Truth::no) << label;
      EXPECT_EQ(x.less(x.sqrt(s), h), Truth::no) << label;
    }
  }
}

// The x·(u/x) cancellation's form does not depend on the order the factors were made or multiplied in: (u/s)·(s/t)·t
// and (u/s)·(s/t)·(t/w)·w are u in every order (s = √(3·2^N), t = 2^N + 1, w = 2^N + 3, u = π + 1). (A
// quotient read before a cancellation left its denominator's factor was not read again, and half the orders kept a
// quotient.)
TEST(ExactOpenForms, ACancellationDoesNotDependOnTheOrderOfItsFactors) {
  for (const std::size_t length : {3U, 4U}) {
    std::vector<std::size_t> making(length);
    std::ranges::iota(making, std::size_t{0});
    do {
      std::vector<std::size_t> multiplying(length);
      std::ranges::iota(multiplying, std::size_t{0});
      do {
        Context c;
        Formulas f;
        ExactExprs x(c, f);
        const auto two = [&](int) { return x.pow_open(x.number(Rational(2)), x.number(Rational(power2(40)))); };
        const XId s = x.sqrt(x.mul(x.number(Rational(3)), two(0)));
        const XId t = x.add(two(0), x.number(Rational(1)));
        const XId w = x.add(two(0), x.number(Rational(3)));
        const XId u = x.add(x.pi(), x.number(Rational(1)));
        std::vector<std::function<XId()>> makers{[&] { return x.quotient(u, s); }, [&] { return x.quotient(s, t); }};
        if (length == 3) {
          makers.emplace_back([&] { return t; });
        } else {
          makers.emplace_back([&] { return x.quotient(t, w); });
          makers.emplace_back([&] { return w; });
        }
        std::vector<XId> made(length);
        for (const std::size_t i : making) {
          made[i] = makers[i]();
        }
        XId product = made[multiplying.front()];
        for (std::size_t k = 1; k < length; ++k) {
          product = x.mul(product, made[multiplying[k]]);
        }
        EXPECT_EQ(product, u) << length << ": " << x.text(product);
      } while (std::ranges::next_permutation(multiplying).found);
    } while (std::ranges::next_permutation(making).found);
  }
}

// A nearest double is finite, and a zero is +0: a positive value whose ball reaches below 0 rounded to −0.0, and one
// past the largest double to inf.
TEST_F(ExactExprTest, ANearestDoubleIsFiniteAndItsZeroPositive) {
  const XId tiny = exprs.pow(q(2, 3), exprs.number(Rational(Integer(INT64_MAX)) + Rational(2))); // (2/3)^(2^63 + 1)
  const std::optional<double> d = exprs.nearest(tiny);
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(*d, 0.0);
  EXPECT_FALSE(std::signbit(*d));
  EXPECT_FALSE(exprs.nearest(exprs.pow(n(2), n(1100))).has_value());            // a number past DBL_MAX
  EXPECT_FALSE(exprs.nearest(exprs.neg(exprs.pow(n(2), n(1100)))).has_value()); // and below its negation
  const std::optional<double> tinyNegative = exprs.nearest(exprs.neg(exprs.pow(n(2), n(-1100))));
  ASSERT_TRUE(tinyNegative.has_value());
  EXPECT_FALSE(std::signbit(*tinyNegative)); // a tiny negative: +0
  EXPECT_EQ(exprs.nearest(exprs.pow(n(2), n(-1074))), std::numeric_limits<double>::denorm_min());
}

// The shared text is measured as TextSize counts a text, a number's limbs too (24
// angles of 2^24 bits each are 72 nodes): past the text budget the trees
// within it are printed and the rest marked; a leaf counts at each read, a leaf having no name.
TEST_F(ExactExprTest, SharedTextCountsANumbersLimbs) {
  Budget b;
  b.text_size = 64;
  Context small(Domain(), b);
  Formulas f;
  ExactExprs x(small, f);
  const auto angle = [&](std::uint64_t bits) {
    return x.mul(x.number(*Rational::fraction(Integer(1), power2(bits))), x.pi());
  };
  constexpr std::uint64_t word = 64; // a limb's bits
  const auto marked = [](const std::string &text) { return text.starts_with("<not printed"); };
  // a number past the budget alone, beside a short angle: four nodes, the long one marked
  const ExactExprs::SharedText one = x.shared_text(std::vector<XId>{angle(word * 64), angle(3)});
  ASSERT_EQ(one.roots.size(), 2U);
  EXPECT_TRUE(marked(one.roots[0])) << one.roots[0].substr(0, 80);
  EXPECT_EQ(one.roots[1], x.text(angle(3)));
  // two of half the budget each pass it together: the first printed, the second marked
  const ExactExprs::SharedText two = x.shared_text(std::vector<XId>{angle(word * 32), angle(word * 32 + 1)});
  EXPECT_FALSE(marked(two.roots[0]));
  EXPECT_TRUE(marked(two.roots[1]));
  // within it, the shared form: both printed as they are
  const ExactExprs::SharedText within = x.shared_text(std::vector<XId>{angle(word * 8), angle(word * 8 + 1)});
  EXPECT_EQ(within.roots, (std::vector<std::string>{x.text(angle(word * 8)), x.text(angle(word * 8 + 1))}));
  // one number of an eighth of the budget read by sixteen products: about twice the budget as printed
  const XId shared = x.number(*Rational::fraction(Integer(1), power2(word * 8)));
  std::vector<XId> many;
  for (std::int64_t k = 1; k <= 16; ++k) {
    many.push_back(x.mul(shared, x.exp(x.number(Rational(k)))));
  }
  const ExactExprs::SharedText reads = x.shared_text(many);
  std::uint64_t printed = 0;
  std::size_t unprinted = 0;
  for (std::size_t k = 0; k < many.size(); ++k) {
    if (marked(reads.roots[k])) {
      ++unprinted;
    } else {
      const std::optional<std::uint64_t> size =
          x.text_size(many[k]).tree.atMost(std::numeric_limits<std::uint64_t>::max());
      ASSERT_TRUE(size.has_value());
      printed += *size;
    }
  }
  EXPECT_LE(printed, b.text_size);
  EXPECT_GT(unprinted, 0U);
  EXPECT_GT(printed, 0U);
}

// A rational power folds by squaring within the budget's bits, and is left as a power past them, exact all the same
// ((123456789/987654321)^65535 is folded by squaring, not multiplied 65535 times).
TEST_F(ExactExprTest, RationalPowersWithinTheBits) {
  const XId folded = exprs.pow(q(123456789, 987654321), n(65535));
  const std::optional<Rational> value = exprs.rational(folded);
  ASSERT_TRUE(value.has_value());
  EXPECT_GT(value->denominator_bits(), 65535U * 26); // 109739369^65535, the fraction reduced by 9
  EXPECT_EQ(exprs.pow(q(-2, 3), n(-3)), q(-27, 8));
  EXPECT_EQ(exprs.pow(n(0), n(-5)), n(0)); // 0^−k = 0
  const XId huge = exprs.pow(q(3, 2), exprs.number(Rational(static_cast<std::int64_t>(std::uint64_t{1} << 40U))));
  EXPECT_FALSE(exprs.rational(huge).has_value()); // 2^40 · log2(3) bits: past Budget::number_bits, not built
  EXPECT_EQ(exprs.node(huge).op, XOp::pow);
  EXPECT_EQ(exprs.is_zero(huge), Truth::no);
  EXPECT_EQ(exprs.less(n(1), huge), Truth::yes);
  const XId root =
      exprs.pow(exprs.sqrt(n(2)),
                exprs.number(Rational(static_cast<std::int64_t>(std::uint64_t{1} << 30U)))); // √2^(2^30) = 2^(2^29)
  EXPECT_FALSE(exprs.rational(root).has_value());
  EXPECT_EQ(exprs.pow(exprs.sqrt(n(2)), n(7)), exprs.mul(n(8), exprs.sqrt(n(2))));
}

} // namespace
} // namespace marble::math

namespace marble::math {
namespace {

// A root of unity is one form: past a half turn, −1 times one before it, so that i³ + i cancels by its form,
// and a product of roots is one root.
TEST(ExactRootsTest, OneFormEach) {
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const auto r = [&](std::int64_t p, std::int64_t q) { return x.root(*Rational::fraction(Integer(p), Integer(q))); };
  const XId i = x.imag();
  EXPECT_EQ(x.add(x.pow(i, x.number(Rational(3))), i), x.number(Rational(0)));
  EXPECT_EQ(r(3, 4), x.neg(i));
  EXPECT_EQ(x.mul(i, i), x.number(Rational(-1)));
  EXPECT_EQ(x.mul(r(1, 3), r(1, 3)), r(2, 3));
  EXPECT_EQ(x.is_real(x.add(i, x.conj(i))), Truth::yes); // i − i
  // A cyclotomic relation (ω² + ω + 1 = 0) and the realness of z + conj z beyond ±1, ±i are past these forms (a
  // cyclotomic basis would reach them): unknown, the safe branch, never a wrong answer.
  EXPECT_NE(x.is_zero(x.add(std::vector<XId>{r(2, 3), r(1, 3), x.number(Rational(1))})), Truth::no);
  EXPECT_NE(x.is_real(x.add(r(1, 5), x.conj(r(1, 5)))), Truth::no);
  EXPECT_NE(x.is_real(x.add(r(4, 5), x.conj(r(4, 5)))), Truth::no);
  EXPECT_EQ(x.arg(r(3, 4)), x.mul(x.number(*Rational::fraction(Integer(-1), Integer(2))), x.pi())); // −π/2
  EXPECT_EQ(x.arg(r(2, 3)), x.mul(x.number(*Rational::fraction(Integer(-2), Integer(3))), x.pi()));
  EXPECT_EQ(x.arg(r(1, 3)), x.mul(x.number(*Rational::fraction(Integer(2), Integer(3))), x.pi()));
  EXPECT_EQ(x.quotient(x.number(Rational(1)), r(1, 3)), r(2, 3));
}

} // namespace
} // namespace marble::math

namespace marble::math {
namespace {

// max leaves out an item decided below another, and a / a is 1 for a decided nonzero: the loader's angle of a complex
// value, arccos(|z| / max(1, |z|)) with |z| > 1, is arccos(1) = 0, a real number by its form.
TEST(ExactMaxTest, DecidedItemsAndQuotients) {
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const XId one = x.number(Rational(1));
  const XId z = x.abs(x.sub(x.neg(one), x.mul(x.imag(), x.pi()))); // |−1 − iπ| = √(1 + π²)
  EXPECT_EQ(x.max(one, z), z);
  EXPECT_EQ(x.max(std::vector<XId>{x.pi(), one, x.sqrt(x.number(Rational(2)))}), x.pi());
  EXPECT_EQ(x.quotient(z, z), one);
  EXPECT_EQ(x.acos(x.quotient(z, x.max(one, z))), x.number(Rational(0)));
  EXPECT_EQ(x.quotient(x.number(Rational(0)), x.number(Rational(0))), x.number(Rational(0))); // 0 / 0 = 0
  Rational tiny(1);
  for (int k = 0; k < 400; ++k) {
    tiny = tiny * *Rational::fraction(Integer(1), Integer(10));
  }
  const XId unsure = x.sub(x.exp(x.number(tiny)), one); // not decided nonzero: a / a stays
  EXPECT_NE(x.quotient(unsure, unsure), one);
  EXPECT_FALSE(x.evaluable(x.arg(unsure)));
  EXPECT_TRUE(x.evaluable(x.arg(z)));
}

} // namespace
// A negative real base's integer power has its sign by its form, so its quotient by the positive power is ±1: the
// per-value loader's arccos(entry / max) at an argument exactly ±1, which no enclosure decides real.
TEST(ExactExprs, ANegativeBasesPowerHasItsSignByItsForm) {
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const auto q = [&](std::int64_t k) { return x.number(Rational(k)); };
  const XId e = x.exp(q(1));
  EXPECT_EQ(x.quotient(x.pow(x.neg(e), q(2)), x.pow(e, q(2))), q(1));
  EXPECT_EQ(x.quotient(x.pow(x.neg(e), q(3)), x.pow(e, q(3))), q(-1));
  EXPECT_EQ(x.is_real(x.acos(x.quotient(x.pow(x.neg(e), q(2)), x.pow(e, q(2))))), Truth::yes);
  const XId half = x.exp(x.number(*Rational::fraction(Integer(1), Integer(2))));
  const XId scaled = x.mul(half, x.number(*Rational::fraction(Integer(-3), Integer(2))));
  EXPECT_EQ(x.quotient(x.pow(scaled, q(2)), x.pow(x.neg(scaled), q(2))), q(1));
  const XId log2 = x.log(q(2));
  const XId minus = x.sub(log2, q(1)); // log 2 - 1 < 0: a sum
  EXPECT_EQ(x.quotient(x.pow(minus, q(2)), x.pow(x.sub(q(1), log2), q(2))), q(1));
  EXPECT_EQ(x.pow(x.neg(e), q(-1)), x.neg(x.pow(e, q(-1))));
  // a negative base negation only wraps: −1·(1/π), and log(π/4). The magnitude's power is not split back into the
  // negative base's (a stack overflow)
  const XId over = x.quotient(q(-1), x.pi());
  EXPECT_EQ(x.is_real(x.pow(over, q(2))), Truth::yes);
  EXPECT_EQ(x.less(x.pow(over, q(3)), q(0)), Truth::yes);
  const XId logged = x.log(x.quotient(x.pi(), q(4)));
  EXPECT_EQ(x.less(x.pow(logged, q(3)), q(0)), Truth::yes);
  EXPECT_EQ(x.less(q(0), x.pow(logged, q(2))), Truth::yes);
  // a real product keeps its power: (3e)^k needs no 3^k as a number
  EXPECT_NE(x.pow(x.mul(q(3), e), q(2)), x.mul(q(9), x.pow(e, q(2))));
  // a root of unity's power folds: (√e·ω)^4 for ω = e^(iπ/4) is −e², a negative real by its form, where its argument at
  // the branch cut must not be left undecided, nor a circuit's sign wrong
  const XId w = x.root(*Rational::fraction(Integer(1), Integer(8)));
  const XId z = x.pow(x.mul(half, w), q(4));
  EXPECT_EQ(x.is_real(z), Truth::yes);
  EXPECT_EQ(x.less(z, q(0)), Truth::yes);
  EXPECT_EQ(x.pow(x.mul(half, w), q(8)), x.pow(half, q(8)));
  // a complex base or a sign no decision gives keeps its power
  EXPECT_NE(x.pow(x.add(e, x.imag()), q(2)), x.pow(x.neg(x.add(e, x.imag())), q(2)));
}

// A power of an exponential of a real value is the exponential of the product: exp(a)^b is exp(b·Log(exp a)), and
// Log(exp a) is a for a real a, whatever b. So e^(log 2) is 2 as it is built, where it was a power no decision read
// (its decimal on a rounding boundary was refined until the allowance ended). An exponential of a value not real
// keeps its power: Log(exp(7i)) is (7 − 2π)·i, and exp(7i)^(1/3) is not exp(7i/3).
TEST(ExactExprs, APowerOfARealExponentialIsTheExponentialOfTheProduct) {
  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
  const auto q = [&](std::int64_t k) { return x.number(Rational(k)); };
  const XId third = x.number(*Rational::fraction(Integer(1), Integer(3)));
  const XId e = x.exp(q(1));
  const XId log2 = x.log(q(2));
  EXPECT_EQ(x.pow(e, log2), q(2));
  EXPECT_EQ(x.pow_open(e, log2), q(2));
  EXPECT_EQ(x.pow(x.exp(q(3)), log2), q(8));
  EXPECT_EQ(x.sub(x.pow(e, log2), q(2)), q(0));
  EXPECT_EQ(x.pow(e, x.pi()), x.exp(x.pi()));
  EXPECT_EQ(x.pow(e, third), x.exp(third));
  const XId sum = x.add(q(1), x.pi()); // a real sum
  EXPECT_EQ(x.pow(x.exp(sum), log2), x.exp(x.mul(sum, log2)));
  // an exponent that is not real: exp(π)^i is exp(iπ), −1
  EXPECT_EQ(x.pow(x.exp(x.pi()), x.imag()), q(-1));
  // a value not real under the exponential: the power is kept, and is not the exponential of the product
  const XId turned = x.exp(x.mul(q(7), x.imag()));
  const XId kept = x.pow(turned, third);
  const XId product = x.exp(x.mul(x.mul(q(7), x.imag()), third));
  EXPECT_NE(kept, product);
  EXPECT_EQ(x.equals(kept, product), Truth::no);
  // a value whose realness no form gives: kept
  const XId open = x.exp(x.acos(q(2))); // arccos 2 is not real
  EXPECT_NE(x.pow(open, x.pi()), x.exp(x.mul(x.acos(q(2)), x.pi())));
}

// Two numbers are compared by their values: neither equals nor less builds anything (a number is interned by its
// value, so two ids are two values), and each answer is exact however close the two are. Generator: integers past
// 2^53 one apart, fractions 2^-k apart, numbers past the doubles' range, and negatives, each pair asked in both orders.
TEST_F(ExactExprTest, TwoNumbersAreComparedByTheirValuesWithNothingBuilt) {
  std::vector<std::pair<Rational, Rational>> pairs;
  for (const std::uint64_t bits : {std::uint64_t{60}, std::uint64_t{200}, std::uint64_t{1100}, std::uint64_t{5000}}) {
    const Integer big = value_or_fail(pow(Integer(2), bits, Budget{}));
    pairs.emplace_back(Rational(big), Rational(big + Integer(1)));
    pairs.emplace_back(Rational(Integer(0) - big - Integer(1)), Rational(Integer(0) - big));
    const Rational third = *Rational::fraction(Integer(1), Integer(3));
    pairs.emplace_back(third, third + *Rational::fraction(Integer(1), big));
  }
  for (const auto &[low, high] : pairs) {
    const XId a = exprs.number(low);
    const XId b = exprs.number(high);
    const std::size_t made = exprs.size();
    const std::uint64_t held = ctx.nodes_held();
    EXPECT_EQ(exprs.equals(a, b), Truth::no);
    EXPECT_EQ(exprs.equals(b, a), Truth::no);
    EXPECT_EQ(exprs.less(a, b), Truth::yes);
    EXPECT_EQ(exprs.less(b, a), Truth::no);
    EXPECT_EQ(exprs.equals(a, exprs.number(low)), Truth::yes);
    EXPECT_EQ(exprs.size(), made) << low.text() << " and " << high.text();
    EXPECT_EQ(ctx.nodes_held(), held);
  }
}

} // namespace marble::math
