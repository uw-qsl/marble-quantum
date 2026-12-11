// The meter charges each operation for the work it does, where it is done (Budget::compilation_steps): a refusal comes
// within a small multiple of the budget's time, and cheap work is not refused.
#include <format>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"

namespace marble::math {
namespace {

using testing::read;
using testing::refused;
using testing::sum_of;
using testing::value_or_fail;

// x of MergedExponentsAreCharged, built in `ctx`.
PolyId build_merged(Context &ctx);

// A product's result is checked on every return: a memoized product over the budget was accepted the second time.
TEST(Meter, AProductOverTheBudgetIsRefusedEveryTime) {
  Context ctx(Domain(), Budget{.number_bits = 700});
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(refused(ctx.parse("(3^300 + x) * (3^300 + y)")));
  }
}

// A product is charged a step for each monomial it interns, at one step each: 40,000 new monomials cost at least
// 40,000 steps, whatever the product's other charges.
TEST(Meter, AProductIsChargedEachMonomialItInterns) {
  Context ctx;
  const PolyId x = read(ctx, sum_of("x", 200));
  const PolyId y = read(ctx, sum_of("y", 200));
  EXPECT_GE(testing::steps_in(ctx, [&] { value_or_fail(ctx.mul(x, y)); }), 200U * 200U);
}

// The reader's divisions and minus signs are products, metered: 200 divisions of a sum of 50,000 terms are refused
// at a work budget of 200.
TEST(Meter, DivisionsAndMinusSignsAreCharged) {
  std::string divided = sum_of("x", 50'000);
  for (int i = 0; i < 200; ++i) {
    divided += "/3";
  }
  Context divisions(Domain(), Budget{.compilation_steps = 200});
  EXPECT_TRUE(refused(divisions.parse(divided)));
  Context minus_signs(Domain(), Budget{.compilation_steps = 200});
  EXPECT_TRUE(refused(minus_signs.parse(std::string(400, '-') + sum_of("x", 50'000))));
}

// A digit at the top of its range is reduced by p^W, built once a class, with a quotient of a limb: charged a power of
// the digit's width apiece (590 steps for p = 2), 2,000 such terms fit a budget of 10^6.
TEST(Meter, DigitsAtTheTopOfTheirRangeAreCheap) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  std::string text;
  for (int i = 0; i < 2000; ++i) {
    text += std::format("{}2^(n{} + 16383)", i == 0 ? "" : " + ", i);
  }
  value_or_fail(ctx.parse(text));
}

// x^1 is x: evaluate must not charge a power by squaring for each such factor.
TEST(Meter, AFactorToTheFirstPowerIsNotAPower) {
  std::string text;
  for (int i = 0; i < 100; ++i) {
    text += std::format("{}y{} * 2^n", i == 0 ? "" : " + ", i);
  }
  const std::unique_ptr<Context> limited =
      testing::budgeted(Budget{.compilation_steps = 100'000}, {text}, testing::domain_of("n >= 0"));
  Context &ctx = *limited;
  const PolyId p = read(ctx, text);
  Assignment at;
  at.set(*ctx.param("n"), Integer(1'000'000));
  for (int i = 0; i < 100; ++i) {
    at.set(*ctx.param(std::format("y{}", i)), Integer(1));
  }
  value_or_fail(ctx.evaluate(p, at));
}

// evaluate charges the denotation's operations where they run: a power left 3^(n + i) uncharged (an
// isum of 200 of them must be refused at a budget of 25,000 steps).
TEST(Meter, PowersInEvaluateAreCharged) {
  const char *text = "isum[200](mod(pow(3, n + $1), 7))";
  const std::unique_ptr<Context> limited = testing::budgeted(Budget{.compilation_steps = 25'000}, {text});
  Context &ctx = *limited;
  const PolyId p = read(ctx, text);
  Assignment at;
  at.set(*ctx.param("n"), Integer(8'000'000));
  EXPECT_TRUE(refused(ctx.evaluate(p, at), "steps of work"));
}

// A product whose monomials share a base merges their exponents, a sum of their terms per pair: charged with the pair.
// x has 150 terms 2^(a_0 + ... + a_299 + i b); x^2 merges 301 exponent terms a pair, uncharged.
TEST(Meter, MergedExponentsAreCharged) {
  Context probe; // the work of building x, to give the power its own 100,000 steps
  const std::uint64_t building = [&] {
    build_merged(probe);
    return probe.work_spent();
  }();
  Context ctx(Domain(), Budget{.compilation_steps = building + 100'000});
  const PolyId x = build_merged(ctx);
  EXPECT_TRUE(refused(ctx.pow(x, 2), "steps of work"));
}

PolyId build_merged(Context &ctx) {
  std::vector<PolyId> as;
  as.reserve(300);
  for (int i = 0; i < 300; ++i) {
    as.push_back(ctx.symbol(*ctx.param(std::format("a{}", i))));
  }
  const PolyId a = value_or_fail(ctx.power(Integer(2), value_or_fail(ctx.sum(as))));
  const PolyId b = ctx.symbol(*ctx.param("b"));
  std::vector<PolyId> powers;
  powers.reserve(150);
  for (int i = 1; i <= 150; ++i) {
    powers.push_back(value_or_fail(ctx.power(Integer(2), value_or_fail(ctx.scale(b, Rational(i))))));
  }
  return value_or_fail(ctx.mul(a, value_or_fail(ctx.sum(powers))));
}

// The reader's minus and division scale, as sums add: linear, metered, and without a product's checks of its result,
// so a canonical text reads back within the budget that made it; and every value is within the nodes budget, a sum's
// as a product's, so a negated sum is accepted exactly where the sum is.
TEST(Meter, MinusAndDivisionAreLinear) {
  const std::string c = (Integer(2) * *pow(Integer(2), 397, Budget{}) + Integer(1)).text(); // 2^398 + 1
  const Budget bits{.number_bits = 400};
  Context ctx(Domain(), bits);
  const PolyId twice = value_or_fail(ctx.parse(std::format("-{} - {}", c, c)));
  Context fresh(Domain(), bits); // ids are the Context's own: the texts are compared
  EXPECT_EQ(fresh.text(value_or_fail(fresh.parse(ctx.text(twice)))), ctx.text(twice));
  for (const std::string &text : {sum_of("x", 2000), "-" + sum_of("x", 2000), sum_of("x", 2000) + "/3"}) {
    Context enough(Domain(), Budget{.value_size = 2000}); // a refusal ends a compilation: one Context each
    value_or_fail(enough.parse(text));
    Context fewer(Domain(), Budget{.value_size = 1999});
    EXPECT_TRUE(refused(fewer.parse(text), "value_size")) << text.substr(0, 20);
  }
}

// prime_factors reports the divisions it made also when it refuses.
TEST(Meter, RefusedSplitsReportTheirWork) {
  std::uint64_t spent = 0;
  const Integer big = *pow(Integer(2), 4096, Budget{}) * Integer(3) + Integer(1);
  EXPECT_TRUE(refused(prime_factors(big * big, Budget{.compilation_steps = 1000}, &spent)));
  EXPECT_GT(spent, 1000U);
}

// The reader's opaque operations fold and expand on its meter: pow(p, 35) inside mod is charged to it, 40 of them
// at a work budget of 1,000.
TEST(Meter, OpaqueOperationsAreCharged) {
  std::string text;
  for (int i = 0; i < 40; ++i) {
    text += std::format("{}mod(pow(a + b + c + d + {}, 35), 2)", i == 0 ? "" : " + ", i + 1);
  }
  Context ctx(Domain(), Budget{.compilation_steps = 1000});
  EXPECT_TRUE(refused(ctx.parse(text), "steps of work"));
}

// The decider runs on the reader's meter: a power's exponent is decided on the reader's meter, 300 powers
// with exponents of 200 parameters, at a work budget of 1,000. A decision cut short by the
// meter refuses over the budget; one the decider cannot make is error.domain.
TEST(Meter, DecidingAPowerIsChargedToTheReader) {
  std::string exponent = "a0";
  for (int i = 1; i < 200; ++i) {
    exponent += std::format(" + a{}", i);
  }
  std::string text;
  for (int i = 0; i < 300; ++i) {
    text += std::format("{}n^({} + {} * b)", i == 0 ? "" : " + ", exponent, i + 1);
  }
  Context small(Domain(), Budget{.compilation_steps = 1000});
  const std::expected<PolyId, Error> cut = small.parse(text);
  EXPECT_TRUE(refused(cut, "steps of work"));
  EXPECT_EQ(cut.error().code, ErrorCode::budget_exceeded);
  Context ctx;
  value_or_fail(ctx.parse(text));
  const std::expected<PolyId, Error> undecided = ctx.parse("d^(L - 1)");
  ASSERT_FALSE(undecided.has_value());
  EXPECT_EQ(undecided.error().code, ErrorCode::domain);
}

} // namespace
} // namespace marble::math
