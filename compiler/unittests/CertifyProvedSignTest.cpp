// A bound is positive at a size only where that is proved (BoundValues::at, Certify/Facts.h): by its exact rational, or
// by an enclosure of it whose real part's lower end is positive. Its ball's midpoint, rounded to a double, ranks bounds
// and proves nothing: a ball that holds 0 can have a positive midpoint about a negative value. A bound whose sign is
// not proved is not reported as a lower bound, no tightness constant is read from it, and it stands in for no other
// bound.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "CertifyVerdictsFixture.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::Rational;
using math::XId;
using testing::Fixture;
using testing::TestCertificate;

// ⌊√n·2^bits⌋/2^bits: below √n by less than 2^−bits, n no square.
Rational rootBelow(std::int64_t n, std::uint64_t bits) {
  const Integer scaled = Integer(n) * math::power2(2 * bits);
  Integer root;
  fmpz_sqrt(root.raw(), scaled.raw());
  return *Rational::fraction(root, math::power2(bits));
}

// Values next to 0 whose signs are known by their construction: q − (√j + √k), q the two roots' values below them at
// 400 bits added, is negative and within 2^−399 of 0, and q + 2^−398 − (√j + √k) is positive and as near. Their balls
// at the precision a value's double is read at (256 bits) hold 0, so the sign of a midpoint is the rounding's, not the
// value's; a ball at 1024 bits is narrower than 2^−400 and shows the sign.
struct NearZero {
  XId value;
  bool positive;
};
std::vector<NearZero> nearZero(math::ExactExprs &x) {
  constexpr std::uint64_t kBits = 400;
  const std::vector<std::int64_t> nonSquares{2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 21, 22, 23};
  std::vector<NearZero> out;
  for (std::size_t a = 0; a < nonSquares.size(); ++a) {
    for (std::size_t b = a + 1; b < nonSquares.size(); ++b) {
      const XId roots = x.add(x.sqrt(x.number(Rational(nonSquares[a]))), x.sqrt(x.number(Rational(nonSquares[b]))));
      const Rational below = rootBelow(nonSquares[a], kBits) + rootBelow(nonSquares[b], kBits);
      const Rational above = below + *Rational::fraction(Integer(1), math::power2(kBits - 2));
      out.push_back({.value = x.sub(x.number(below), roots), .positive = false});
      out.push_back({.value = x.sub(x.number(above), roots), .positive = true});
    }
  }
  return out;
}

// The negative values whose midpoint is positive: the ones a sign read from the midpoint called positive.
bool midpointMisleads(math::ExactExprs &x, const NearZero &near) {
  return !near.positive && x.approx(near.value).real() > 0;
}

// The class: each value next to 0 is called positive exactly when it is, whatever its midpoint shows. Which of them
// have a positive midpoint about a negative value the rounding decides; the family must hold one, or the test has lost
// its case.
TEST(ProvedSignTest, ABoundIsPositiveOnlyWhereProved) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const XId zero = f.number(0);
  std::size_t misleading = 0;
  for (const NearZero &near : nearZero(f.x)) {
    SCOPED_TRACE(f.x.text(near.value));
    ASSERT_EQ(f.x.less(zero, near.value), near.positive ? math::Truth::yes : math::Truth::no); // the construction
    const std::optional<BoundValue> read = values.at(Bound{.value = near.value, .rule = "near 0", .from = {}});
    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->positive, near.positive);
    misleading += midpointMisleads(f.x, near) ? 1 : 0;
  }
  EXPECT_GT(misleading, 0U);
}

// A negative bound whose midpoint is positive is no lower bound: alone, its decimal, its end of the ratio and a tight
// verdict were made from it (α/lo, a negative number, claimed as the constant); beside a proved bound 1/2 of α = 1, the
// constant is that bound's, 2, and no other claim is listed.
TEST(ProvedSignTest, NoTightConstantFromABoundOfUnprovedSign) {
  Fixture f;
  const std::vector<NearZero> family = nearZero(f.x);
  const auto negative = std::ranges::find_if(family, [&](const NearZero &near) { return midpointMisleads(f.x, near); });
  ASSERT_NE(negative, family.end());
  Facts alone;
  alone.lo.push_back(Bound{.value = negative->value, .rule = "a negative bound", .from = {}});
  const TestCertificate shown = f.run(alone, f.number(1));
  EXPECT_EQ(shown.report.lo.decimal, "unknown");
  EXPECT_EQ(shown.report.ratioHigh, "unknown");
  EXPECT_EQ(shown.report.verdicts.tight, "unknown");
  EXPECT_TRUE(shown.report.verdicts.constant.empty());
  EXPECT_TRUE(shown.report.verdicts.earlierTightClaims.empty());

  Facts beside = alone;
  beside.lo.push_back(
      Bound{.value = f.x.number(*Rational::fraction(Integer(1), Integer(2))), .rule = "a half", .from = {}});
  const TestCertificate both = f.run(beside, f.number(1));
  EXPECT_EQ(both.report.lo.rule, "a half");
  EXPECT_EQ(both.report.verdicts.tight, "yes");
  EXPECT_EQ(both.report.verdicts.constant, "2.000000000");
  EXPECT_TRUE(both.report.verdicts.earlierTightClaims.empty());
}

// A bound whose sign is not proved stands in for no other (dominates): a proved bound 2^−300, whose midpoint is below
// its, is kept beside it, as it is not beside a proved bound 1.
TEST(ProvedSignTest, ABoundOfUnprovedSignDominatesNone) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const std::vector<NearZero> family = nearZero(f.x);
  const auto negative = std::ranges::find_if(family, [&](const NearZero &near) { return midpointMisleads(f.x, near); });
  ASSERT_NE(negative, family.end());
  const Bound unproved{.value = negative->value, .rule = "a negative bound", .from = {}};
  const Bound tiny{
      .value = f.x.number(*Rational::fraction(Integer(1), math::power2(300))), .rule = "2^-300", .from = {}};
  ASSERT_GT(f.x.approx(unproved.value).real(), f.x.approx(tiny.value).real());
  EXPECT_FALSE(dominates(values, unproved, tiny));
  EXPECT_TRUE(dominates(values, Bound{.value = f.number(1), .rule = "one", .from = {}}, tiny));
}

// A bound is real by the rule that made it, whatever its form: a cubic's real root written by its formula passes
// through complex numbers (three real roots: the square root under the cube roots is of a negative number), as a Ritz
// value over three vectors does. No ball of it has an imaginary part of exactly 0, so no ball shows it real; its sign
// is proved by its real part's: the root 2.398… of x³ − 7x + 3, u + v with u³ and v³ = −3/2 ± √(9/4 − 343/27), is
// positive, its opposite is not, and a value that is not real (u alone) is not.
TEST(ProvedSignTest, ARealValueWrittenThroughComplexNumbersIsPositiveByItsRealPart) {
  Fixture f;
  const math::Names fixed;
  BoundValues values(f.x, f.failures, f.targets.front(), fixed);
  const auto q = [&](std::int64_t top, std::int64_t bottom) {
    return f.x.number(*Rational::fraction(Integer(top), Integer(bottom)));
  };
  const XId under = f.x.sqrt(
      f.x.number(*Rational::fraction(Integer(9), Integer(4)) - *Rational::fraction(Integer(343), Integer(27))));
  const XId u = f.x.pow(f.x.add(q(-3, 2), under), q(1, 3));
  const XId v = f.x.pow(f.x.sub(q(-3, 2), under), q(1, 3));
  const XId root = f.x.add(u, v);
  ASSERT_FALSE(f.x.real_ball(root).has_value()) << "the root is real by its form: the test has lost its case";
  ASSERT_GT(f.x.approx(root).real(), 2.0);
  const auto positive = [&](XId value) {
    const std::optional<BoundValue> read = values.at(Bound{.value = value, .rule = "a cubic's root", .from = {}});
    return read.has_value() && read->positive;
  };
  EXPECT_TRUE(positive(root));
  EXPECT_FALSE(positive(f.x.neg(root)));
  EXPECT_FALSE(positive(u)); // not real: its imaginary part is away from 0
}

} // namespace
} // namespace marble::certify
