// The cost models (Select/CostModel.h): their names read exactly or refused with a reason,
// m = ⌈3·log₂(1/ε)⌉ decided on integers at the boundaries where (1/ε)³ is a power of two and at the extremes of ε,
// monotone in ε, and each model's cost of counts and of expressions.

#include <cmath>
#include <string>

#include <gtest/gtest.h>

#include "mlir/IR/MLIRContext.h"

#include "Select/CostModel.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::select {
namespace {

math::Rational fraction(std::int64_t p, std::int64_t q) {
  return *math::Rational::fraction(math::Integer(p), math::Integer(q));
}

CostModel parsed(std::string_view name) {
  std::expected<CostModel, std::string> model = CostModel::parse(name);
  EXPECT_TRUE(model.has_value()) << name << ": " << (model ? "" : model.error());
  return model.value_or(CostModel());
}
// Its ε and m, -1 where it has none (t+r).
math::Rational epsilonOf(std::string_view name) { return parsed(name).epsilon().value_or(math::Rational(-1)); }
math::Integer mOf(std::string_view name) { return parsed(name).rotationT().value_or(math::Integer(-1)); }

// m is the least integer with (1/ε)³ ≤ 2^m: both inequalities, on integers, at the m the reader gives.
void expectLeast(const math::Rational &epsilon) {
  const math::Integer m = synthesisT(epsilon);
  const math::Integer p = epsilon.numerator();
  const math::Integer q = epsilon.denominator();
  const auto k = static_cast<std::uint64_t>(m.as_int64_safe_to_add().value_or(0));
  EXPECT_FALSE(p * p * p * math::power2(k) < q * q * q) << epsilon.text();
  ASSERT_GE(k, 1U) << epsilon.text();
  EXPECT_LT(p * p * p * math::power2(k - 1), q * q * q) << epsilon.text();
}

TEST(CostModel, TheDefaultIsTPlusR) {
  const CostModel none;
  const CostModel named = parsed("t+r");
  for (const CostModel *m : {&none, &named}) {
    EXPECT_TRUE(m->isDefault());
    EXPECT_EQ(m->name(), "t+r");
    EXPECT_EQ(m->measure(), "T + R");
    EXPECT_EQ(m->headline(), "least α·(T + R)");
    EXPECT_FALSE(m->countsCliffords());
    EXPECT_FALSE(m->epsilon().has_value());
    EXPECT_FALSE(m->rotationT().has_value());
    EXPECT_EQ(m->cost(4, 2, 10), math::Integer(6)); // Cliffords weigh nothing
  }
}

TEST(CostModel, TAtEpsilonWeighsEachRotationByItsSynthesis) {
  const CostModel m = parsed("t@1e-10");
  EXPECT_EQ(m.kind(), CostModel::Kind::tAtEpsilon);
  EXPECT_EQ(m.epsilon(), std::optional(fraction(1, 10'000'000'000)));
  EXPECT_EQ(m.rotationT(), std::optional(math::Integer(100))); // 3·log₂(10^10) = 99.66
  EXPECT_FALSE(m.rotationCliffords().has_value());
  EXPECT_FALSE(m.countsCliffords());
  EXPECT_EQ(m.measure(), "T + 100·R");
  EXPECT_EQ(m.headline(), "least α·(T + 100·R)");
  EXPECT_EQ(m.cost(4, 2, 10), math::Integer(204));
  EXPECT_EQ(m.cost(0, 0, 1000), math::Integer(0));
}

TEST(CostModel, CliffordTAtEpsilonCountsEveryGate) {
  const CostModel m = parsed("clifford+t@1e-10");
  EXPECT_EQ(m.kind(), CostModel::Kind::cliffordTAtEpsilon);
  EXPECT_EQ(m.rotationT(), std::optional(math::Integer(100)));
  EXPECT_EQ(m.rotationCliffords(), std::optional(math::Integer(101))); // the normal form's m + 1
  EXPECT_TRUE(m.countsCliffords());
  EXPECT_EQ(m.measure(), "T + C + 201·R");
  EXPECT_EQ(m.cost(4, 2, 10), math::Integer(4 + 10 + (2 * 201)));
  EXPECT_EQ(m.cost(0, 0, 7), math::Integer(7));
}

// ε's forms, each exactly: decimals with and without a point or an exponent, a fraction, a leading point.
TEST(CostModel, EpsilonIsReadExactly) {
  EXPECT_EQ(epsilonOf("t@0.001"), fraction(1, 1000));
  EXPECT_EQ(epsilonOf("t@1E-3"), fraction(1, 1000));
  EXPECT_EQ(epsilonOf("t@.5"), fraction(1, 2));
  EXPECT_EQ(epsilonOf("t@2.5e-7"), fraction(1, 4'000'000));
  EXPECT_EQ(epsilonOf("t@25e-8"), fraction(1, 4'000'000));
  EXPECT_EQ(epsilonOf("t@1/1024"), fraction(1, 1024));
  EXPECT_EQ(epsilonOf("t@3/6"), fraction(1, 2));
  EXPECT_EQ(epsilonOf("t@0.1e+0"), fraction(1, 10));
}

// The boundary (1/ε)³ = 2^m decided exactly: ε = 1/8 gives m = 9, not 10; just above and below it 9 and 10; and
// 1/1024 = 2^−10 gives 30.
TEST(CostModel, TheCeilingIsExactAtItsBoundaries) {
  EXPECT_EQ(mOf("t@1/8"), math::Integer(9));
  EXPECT_EQ(mOf("t@0.125"), math::Integer(9));
  EXPECT_EQ(mOf("t@0.1251"), math::Integer(9));
  EXPECT_EQ(mOf("t@0.1249"), math::Integer(10));
  EXPECT_EQ(mOf("t@1/2"), math::Integer(3));
  EXPECT_EQ(mOf("t@1/1024"), math::Integer(30));
  EXPECT_EQ(mOf("t@1/1025"), math::Integer(31));
  // (1/ε)³ = 2^9 · (1 + 2^−60)³: past 2^9 by less than a double sees
  const math::Rational close = *math::Rational::fraction(math::power2(60), math::power2(63) + math::Integer(1));
  EXPECT_EQ(synthesisT(close), math::Integer(10));
  expectLeast(close);
  const math::Rational at = *math::Rational::fraction(math::power2(60), math::power2(63));
  EXPECT_EQ(synthesisT(at), math::Integer(9));
}

// The extremes of ε: 1e-3 (30), 1e-30 (299), and far past what a double holds, 1e-400 and 1e-5000 (exact integers).
TEST(CostModel, ExtremeEpsilonsAreExact) {
  EXPECT_EQ(mOf("t@1e-3"), math::Integer(30));
  EXPECT_EQ(mOf("t@1e-30"), math::Integer(299));
  EXPECT_EQ(mOf("t@1e-400"), math::Integer(3987));   // 3·400·log₂ 10 = 3986.31
  EXPECT_EQ(mOf("t@1e-5000"), math::Integer(49829)); // 49828.92
  EXPECT_EQ(mOf("t@0.999"), math::Integer(1));       // 0.0043: at least one T
  for (const char *name : {"t@1e-3", "t@1e-30", "t@1e-400", "t@0.999", "t@7/9", "t@123/1000000"}) {
    expectLeast(epsilonOf(name));
  }
}

// Against the logarithm where it is far from an integer (the doubles decide nothing near one), and monotone: a smaller
// ε never takes fewer T.
TEST(CostModel, TheCeilingIsMonotoneAndMatchesTheLogarithm) {
  math::Integer last(0);
  for (std::int64_t d = 2; d <= 5000; d += 7) {
    const math::Rational epsilon = fraction(1, d);
    const math::Integer m = synthesisT(epsilon);
    EXPECT_FALSE(m < last) << d;
    last = m;
    const double exact = 3 * std::log2(static_cast<double>(d));
    if (std::abs(exact - std::round(exact)) > 1e-6) {
      EXPECT_EQ(m.as_int64_safe_to_add(), std::optional(static_cast<std::int64_t>(std::ceil(exact)))) << d;
    }
    expectLeast(epsilon);
  }
}

// Every malformed name refused, each with what is wrong.
TEST(CostModel, BadNamesAreRefusedWithAReason) {
  const auto refusal = [](std::string_view name) {
    std::expected<CostModel, std::string> model = CostModel::parse(name);
    EXPECT_FALSE(model.has_value()) << name;
    return model ? std::string() : model.error();
  };
  for (const char *name : {"", "T+R", "t + r", " t+r", "tr", "clifford", "clifford+t+r", "toffoli@1e-3", "r@1e-3"}) {
    EXPECT_NE(refusal(name).find("unknown cost model"), std::string::npos) << name;
  }
  EXPECT_NE(refusal("t+r@1e-3").find("takes no ε"), std::string::npos);
  for (const char *name : {"t", "t@", "clifford+t", "clifford+t@"}) {
    EXPECT_NE(refusal(name).find("needs ε"), std::string::npos) << name;
  }
  for (const char *name : {"t@abc", "t@1e", "t@e-3", "t@1e-3.5", "t@-1/2", "t@1/-2", "t@1/2/3", "t@1/0", "t@0x10",
                           "t@1e--3", "t@ 1e-3", "t@."}) {
    EXPECT_NE(refusal(name).find("exact decimal"), std::string::npos) << name;
  }
  for (const char *name : {"t@0", "t@0.0", "t@0/5", "t@1", "t@1.0", "t@2", "t@3/2", "t@1e0", "clifford+t@10"}) {
    EXPECT_NE(refusal(name).find("not in (0, 1)"), std::string::npos) << name;
  }
  // past the bits budget: refused before any power is built
  EXPECT_NE(refusal("t@1e-99999999999999999999").find("[out of a resource: number_bits:"), std::string::npos);
  EXPECT_NE(refusal("t@1e-100000000").find("[out of a resource: number_bits:"), std::string::npos);
}

// The cost of expressions: t+r's is T + R as before the models (the same node), the others' their weights'.
TEST(CostModel, TheCostOfExpressions) {
  mlir::MLIRContext context;
  context.loadDialect<MarbleDialect>();
  math::ExactExprs &x = MarbleDialect::of(&context).exact();
  const math::XId t = x.number(math::Rational(4));
  const math::XId r = x.number(math::Rational(2));
  const math::XId c = x.number(math::Rational(10));
  EXPECT_EQ(CostModel().cost(x, t, r, std::nullopt), x.add(t, r));
  EXPECT_EQ(x.rational(*parsed("t@1e-10").cost(x, t, r, std::nullopt)), math::Rational(204));
  EXPECT_EQ(x.rational(*parsed("clifford+t@1e-10").cost(x, t, r, c)), math::Rational(416));
}

// A model that counts Cliffords given no Cliffords' expression: its caller's fault, returned with the model's name and
// both counts, never a cost that leaves the Cliffords out; the same model given one prices it, and a model that counts
// none ignores one given.
TEST(CostModel, AModelThatCountsCliffordsNeedsTheirExpression) {
  mlir::MLIRContext context;
  context.loadDialect<MarbleDialect>();
  math::ExactExprs &x = MarbleDialect::of(&context).exact();
  const math::XId t = x.number(math::Rational(4));
  const math::XId r = x.number(math::Rational(2));
  const math::XId c = x.number(math::Rational(10));
  const CostModel cliffords = parsed("clifford+t@1e-10");
  const std::expected<math::XId, math::Error> missing = cliffords.cost(x, t, r, std::nullopt);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().code, math::ErrorCode::internal);
  EXPECT_NE(missing.error().message.find("counts Cliffords and needs 1 Cliffords' expression, received 0"),
            std::string::npos)
      << missing.error().message;
  EXPECT_NE(missing.error().message.find(cliffords.name()), std::string::npos) << missing.error().message;
  EXPECT_EQ(x.rational(*cliffords.cost(x, t, r, c)), math::Rational(416)); // the next call, in the same arena
  EXPECT_EQ(CostModel().cost(x, t, r, c), x.add(t, r));
}

} // namespace
} // namespace marble::select
