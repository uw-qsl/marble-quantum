// The cost model's charges (math/lib/Cost.h) where a product, sum, scaling or minimum inside them passes 2^64 - 1:
// each charge is the same formula worked out in exact integers (Integer, the oracle here), and the meter refuses it
// exactly when that true count passes the work budget. At the true number of steps the charge is spent, a step less
// refuses it, and past 2^64 - 1 steps every budget refuses it. Each helper is tried where an intermediate passes 64
// bits while the whole is within them, and where the whole is past them; the expected counts were checked with Python's
// integers (the comments give a few).

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Cost.h"
#include "Metered.h"
#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Integer.h"

namespace marble::math {
namespace {

constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();

Integer of(std::uint64_t v) { return *Integer::from_decimal(std::to_string(v)); }
Integer twoTo(std::uint64_t k) { return power2(k); }
// ⌊a / 2^k⌋ for a natural a.
Integer shiftedDown(const Integer &a, std::uint64_t k) { return divexact(a - modulo_power2(a, k), power2(k)); }
Integer bitWidthOf(const Integer &a) { return of(a.bits()); }

// Cost.h's formulas, in exact integers.
Integer limbsOf(const Integer &bits) { return Integer(1) + shiftedDown(bits, 6); }
Integer productOps(const Integer &x, const Integer &y) {
  const Integer n = x + y;
  return std::min(shiftedDown(x * y, 1), Integer(6) * n * bitWidthOf(n));
}
Integer gcdOps(const Integer &x, const Integer &y) {
  const Integer s = std::min(x, y);
  const Integer log = bitWidthOf(s);
  return shiftedDown(Integer(5) * productOps(x, y), 1) + Integer(2) * log * log * log * s;
}

// Whether a fresh compilation with a work budget of `budget` steps spends `ops` operations, and affords them alike.
bool spendsOps(SaturatingCount ops, std::uint64_t budget) {
  const Context ctx(Domain(), Budget{.compilation_steps = budget, .decision_steps = budget});
  const bool affords = ctx.affords_ops(ops);
  const bool spends = ctx.spend_ops(ops, "a charge").has_value();
  EXPECT_EQ(affords, spends) << "a budget of " << budget << " steps";
  return spends;
}
// Whether a meter with a work budget of `budget` steps spends `steps`.
bool spendsSteps(SaturatingCount steps, std::uint64_t budget) {
  const Budget limits{.compilation_steps = budget, .decision_steps = budget};
  detail::Meter meter(limits);
  return meter.spend(steps, "a charge").has_value();
}

// The meter spends a charge exactly when its true count of steps, `trueSteps`, is within the budget.
template <class Spends>
void expectSpentExactlyWithin(Spends spends, const Integer &trueSteps, const std::string &what) {
  if (trueSteps > of(kLargest)) {
    EXPECT_FALSE(spends(kLargest)) << what << ": " << trueSteps.text() << " steps, past every budget";
    return;
  }
  const std::optional<std::uint64_t> steps = trueSteps.as_natural_at_most(kLargest);
  ASSERT_TRUE(steps.has_value()) << what << ": " << trueSteps.text() << " steps is a natural number within 2^64 - 1";
  EXPECT_TRUE(spends(*steps)) << what << ": " << trueSteps.text() << " steps, within as many";
  if (*steps > 0) {
    EXPECT_FALSE(spends(*steps - 1)) << what << ": " << trueSteps.text() << " steps, past one less";
  }
}

struct OpsCase {
  std::string what;
  SaturatingCount charge; // in operations
  Integer byHand;
};

// Every helper of operations that scales its counts or takes a minimum of them: at arguments where a product or sum
// inside passes 2^64 - 1 while the whole is within 2^64 - 1 steps (and, past them, where it is not), the meter spends
// it exactly as its true count allows. product_ops(2^58, 2^58), a product of two numbers of 2^64 - 1 bits, is
// min(2^115, 6 · 2^59 · 60) = 207525870829232455680 operations: 202661983231672320 steps.
TEST(CostSaturation, EveryChargeOfOperationsIsSpentExactlyAsItsTrueCountAllows) {
  const std::vector<OpsCase> cases = {
      {.what = "product_ops(2^58, 2^58)",
       .charge = SaturatingCount(detail::product_ops(std::uint64_t{1} << 58U, std::uint64_t{1} << 58U)),
       .byHand = productOps(twoTo(58), twoTo(58))},
      {.what = "product_ops(2^33, 2^33)",
       .charge = SaturatingCount(detail::product_ops(std::uint64_t{1} << 33U, std::uint64_t{1} << 33U)),
       .byHand = productOps(twoTo(33), twoTo(33))},
      {.what = "product_ops(1, 2^62)",
       .charge = SaturatingCount(detail::product_ops(1, std::uint64_t{1} << 62U)),
       .byHand = productOps(Integer(1), twoTo(62))},
      {.what = "gcd_ops(2^54, 2^54)",
       .charge = SaturatingCount(detail::gcd_ops(std::uint64_t{1} << 54U, std::uint64_t{1} << 54U)),
       .byHand = gcdOps(twoTo(54), twoTo(54))},
      {.what = "gcd_ops(2^60, 2^60)",
       .charge = SaturatingCount(detail::gcd_ops(std::uint64_t{1} << 60U, std::uint64_t{1} << 60U)),
       .byHand = gcdOps(twoTo(60), twoTo(60))},
      {.what = "sort_ops(2^60, 0)",
       .charge = SaturatingCount(detail::sort_ops(std::uint64_t{1} << 60U, 0)),
       .byHand = twoTo(60) * Integer(61) * Integer(16)},
      {.what = "sort_ops(2^64 - 1, 2^64 - 1)",
       .charge = SaturatingCount(detail::sort_ops(kLargest, kLargest)),
       .byHand = of(kLargest) * Integer(64) * Integer(16) + of(kLargest) * Integer(64) * Integer(2)},
      {.what = "division_ops(2^59 - 1, 2^58)",
       .charge = SaturatingCount(detail::division_ops((std::uint64_t{1} << 59U) - 1, std::uint64_t{1} << 58U)),
       .byHand = Integer(2) * productOps(twoTo(58), twoTo(58))},
      {.what = "power_ops(2^64 - 1)",
       .charge = SaturatingCount(detail::power_ops(kLargest)),
       .byHand = Integer(2) * productOps(limbsOf(twoTo(63) - Integer(1)), limbsOf(twoTo(63) - Integer(1))) +
                 Integer(16) * limbsOf(of(kLargest))},
      {.what = "local_term_ops(2^62)",
       .charge = SaturatingCount(detail::local_term_ops(std::uint64_t{1} << 62U)),
       .byHand = Integer(64) + Integer(16) * twoTo(62)},
      {.what = "prime_test_ops(2^62, 2^58)",
       .charge = SaturatingCount(detail::prime_test_ops(std::uint64_t{1} << 62U, std::uint64_t{1} << 58U)),
       .byHand = Integer(3) * twoTo(62) + Integer(2) * productOps(twoTo(62), twoTo(58))},
      {.what = "prime_removal_ops(2^62, 2^63)",
       .charge = SaturatingCount(detail::prime_removal_ops(std::uint64_t{1} << 62U, std::uint64_t{1} << 63U)),
       .byHand = Integer(2) * twoTo(62) * Integer(8 + (6 * 64))},
      {.what = "algebraic_ball_ops(2^40, 2^25)",
       .charge = SaturatingCount(detail::algebraic_ball_ops(std::uint64_t{1} << 40U, std::uint64_t{1} << 25U)),
       .byHand = Integer(8) * twoTo(25) * productOps(limbsOf(twoTo(40)), limbsOf(twoTo(40)))},
      {.what = "algebraic_ball_ops(2^64 - 1, 2^10)",
       .charge = SaturatingCount(detail::algebraic_ball_ops(kLargest, 1U << 10U)),
       .byHand = Integer(8) * twoTo(10) * productOps(limbsOf(of(kLargest)), limbsOf(of(kLargest)))},
      {.what = "algebraic_roots_ops(2^21, 0)",
       .charge = SaturatingCount(detail::algebraic_roots_ops(1U << 21U, 0)),
       .byHand = Integer(600'000) + Integer(8'000) * twoTo(42) * limbsOf(twoTo(21))},
      {.what = "algebraic_roots_ops(2^30, 0)",
       .charge = SaturatingCount(detail::algebraic_roots_ops(1U << 30U, 0)),
       .byHand = Integer(600'000) + Integer(8'000) * twoTo(60) * limbsOf(twoTo(30))},
      {.what = "algebraic_binary_ops(2^9, 2^9, 2^20, 2^20)",
       .charge = SaturatingCount(detail::algebraic_binary_ops(1U << 9U, 1U << 9U, 1U << 20U, 1U << 20U)),
       .byHand = Integer(600'000) + Integer(512) * twoTo(36) * limbsOf(twoTo(30) + twoTo(18))},
      {.what = "algebraic_binary_ops(1, 1, 2^63, 2^63)",
       .charge = SaturatingCount(detail::algebraic_binary_ops(1, 1, std::uint64_t{1} << 63U, std::uint64_t{1} << 63U)),
       .byHand = Integer(512) * limbsOf(twoTo(64) + Integer(1))},
      {.what = "algebraic_binary_ops(2^10, 2^10, 2^30, 2^30)",
       .charge = SaturatingCount(detail::algebraic_binary_ops(1U << 10U, 1U << 10U, 1U << 30U, 1U << 30U)),
       .byHand = Integer(600'000) + Integer(512) * twoTo(40) * limbsOf(twoTo(41) + twoTo(20))},
      {.what = "symbol_prepare_ops(2^22, 0)",
       .charge = SaturatingCount(detail::symbol_prepare_ops(std::uint64_t{1} << 22U, 0)),
       .byHand = (twoTo(22) + Integer(1)) * (twoTo(22) + Integer(1)) * (twoTo(22) + Integer(1)) * limbsOf(twoTo(22))},
      {.what = "pair_ops(2^40, 2^20)",
       .charge = SaturatingCount(detail::pair_ops(std::uint64_t{1} << 40U, 1U << 20U)),
       .byHand = twoTo(40) * (Integer(std::int64_t{4} * 1'024) + Integer(3) * productOps(twoTo(20), twoTo(20)))},
      {.what = "pair_ops(2^50, 2^30)",
       .charge = SaturatingCount(detail::pair_ops(std::uint64_t{1} << 50U, 1U << 30U)),
       .byHand = twoTo(50) * (Integer(std::int64_t{4} * 1'024) + Integer(3) * productOps(twoTo(30), twoTo(30)))},
  };
  for (const OpsCase &c : cases) {
    expectSpentExactlyWithin([&](std::uint64_t budget) { return spendsOps(c.charge, budget); },
                             shiftedDown(c.byHand, 10), c.what);
  }
}

// The helpers of steps: step 5's Taylor shift and evaluation, and the Bernoulli numbers. A shift of 2^20 coefficients
// of 64 bits by a number of 2^20 bits is 1 + ⌊2^40 (2^34 + 2) / 8192⌋ = 2305843009482129409 steps, where dividing the
// saturated 2^64 - 1 charged 2251799813685248; 2^32 Bernoulli numbers are 1 + ⌊2^64 / 512⌋ · 33 = 1188950301625810945.
TEST(CostSaturation, EveryChargeOfStepsIsSpentExactlyAsItsTrueCountAllows) {
  const auto shift = [](std::uint64_t n, std::uint64_t bits, std::uint64_t kBits) {
    return Integer(1) + shiftedDown(of(n) * of(n) * limbsOf(of(bits) + of(n) * of(kBits)), 13);
  };
  const auto evaluation = [](std::uint64_t n, std::uint64_t bits, std::uint64_t xBits) {
    return Integer(1) + shiftedDown(of(n) * limbsOf(of(bits) + of(n) * of(xBits)) * limbsOf(of(xBits)), 13);
  };
  const auto bernoulli = [](std::uint64_t n) { return Integer(1) + shiftedDown(of(n) * of(n), 9) * bitWidthOf(of(n)); };
  struct StepsCase {
    std::string what;
    SaturatingCount charge;
    Integer byHand;
  };
  const std::uint64_t k20 = std::uint64_t{1} << 20U;
  const std::uint64_t k30 = std::uint64_t{1} << 30U;
  const std::vector<StepsCase> cases = {
      {.what = "taylor_shift_steps(2^20, 64, 2^20)",
       .charge = SaturatingCount(detail::taylor_shift_steps(k20, 64, k20)),
       .byHand = shift(k20, 64, k20)},
      {.what = "taylor_shift_steps(2^30, 0, 2^30)",
       .charge = SaturatingCount(detail::taylor_shift_steps(k30, 0, k30)),
       .byHand = shift(k30, 0, k30)},
      {.what = "evaluation_steps(2^20, 64, 2^20)",
       .charge = SaturatingCount(detail::evaluation_steps(k20, 64, k20)),
       .byHand = evaluation(k20, 64, k20)},
      {.what = "evaluation_steps(2^30, 0, 2^30)",
       .charge = SaturatingCount(detail::evaluation_steps(k30, 0, k30)),
       .byHand = evaluation(k30, 0, k30)},
      {.what = "bernoulli_steps(2^32)",
       .charge = SaturatingCount(detail::bernoulli_steps(std::uint64_t{1} << 32U)),
       .byHand = bernoulli(std::uint64_t{1} << 32U)},
      {.what = "bernoulli_steps(2^40)",
       .charge = SaturatingCount(detail::bernoulli_steps(std::uint64_t{1} << 40U)),
       .byHand = bernoulli(std::uint64_t{1} << 40U)},
  };
  EXPECT_EQ(shift(k20, 64, k20), of(2305843009482129409U));
  EXPECT_EQ(bernoulli(std::uint64_t{1} << 32U), of(1188950301625810945U));
  for (const StepsCase &c : cases) {
    expectSpentExactlyWithin([&](std::uint64_t budget) { return spendsSteps(c.charge, budget); }, c.byHand, c.what);
  }
}

// The compilation's charges of products and gcds by their operands' bits (Context.h), at the largest bits: a product of
// two numbers of 2^64 - 1 bits is 202661983231672320 steps, which a budget of that many takes and one less refuses
// (dividing a saturated cost charged 9007199254740991); 2^50 of them are past every budget.
TEST(CostSaturation, TheCompilationsChargesOfProductsAndGcdsAreExact) {
  const auto spendsProducts = [](SaturatingCount count, std::uint64_t bits, std::uint64_t budget) {
    const Context ctx(Domain(), Budget{.compilation_steps = budget, .decision_steps = budget});
    const bool affords = ctx.affords_products(count, bits, bits);
    const bool spends = ctx.spend_products(count, bits, bits, "products").has_value();
    EXPECT_EQ(affords, spends) << "a budget of " << budget << " steps";
    return spends;
  };
  const auto spendsGcds = [](SaturatingCount count, std::uint64_t bits, std::uint64_t budget) {
    const Context ctx(Domain(), Budget{.compilation_steps = budget, .decision_steps = budget});
    return ctx.spend_gcds(count, bits, bits, "gcds").has_value();
  };
  const Integer one = productOps(twoTo(58), twoTo(58));
  EXPECT_EQ(one, *Integer::from_decimal("207525870829232455680"));
  expectSpentExactlyWithin([&](std::uint64_t budget) { return spendsProducts(SaturatingCount(1), kLargest, budget); },
                           shiftedDown(one, 10), "a product of two numbers of 2^64 - 1 bits");
  expectSpentExactlyWithin(
      [&](std::uint64_t budget) { return spendsProducts(SaturatingCount(std::uint64_t{1} << 50U), kLargest, budget); },
      shiftedDown(twoTo(50) * one, 10), "2^50 products of numbers of 2^64 - 1 bits");
  const std::uint64_t bits = ((std::uint64_t{1} << 54U) - 1) * 64; // 2^54 limbs
  expectSpentExactlyWithin([&](std::uint64_t budget) { return spendsGcds(SaturatingCount(1), bits, budget); },
                           shiftedDown(gcdOps(twoTo(54), twoTo(54)), 10), "a gcd of two numbers of 2^54 limbs");
}

// Every count is a count: 2^64 - 1 operations (as many as a saturating helper once charged for a saturated one) are
// 2^54 - 1 steps, spent and afforded under a budget of as many, refused under one less; 2^65 of them are 2^55 steps,
// and 2^64 - 1 products of one-limb numbers are 2 (2^64 - 1) operations, 2^55 - 1 steps. A count past 2^128 is past
// every budget.
TEST(CostSaturation, ACountPastTwoToThe64IsSpentAsItsSteps) {
  expectSpentExactlyWithin([](std::uint64_t budget) { return spendsOps(SaturatingCount(kLargest), budget); },
                           twoTo(54) - Integer(1), "2^64 - 1 operations");
  expectSpentExactlyWithin(
      [](std::uint64_t budget) { return spendsOps(SaturatingCount(std::uint64_t{1} << 62U) * 8, budget); }, twoTo(55),
      "2^65 operations");
  const auto spendsProducts = [](std::uint64_t budget) {
    const Context ctx(Domain(), Budget{.compilation_steps = budget, .decision_steps = budget});
    return ctx.spend_products(SaturatingCount(kLargest), 64, 64, "products").has_value();
  };
  expectSpentExactlyWithin(spendsProducts, twoTo(55) - Integer(1), "2^64 - 1 products of one-limb numbers");
  const SaturatingCount pastAll = SaturatingCount(kLargest) * kLargest * kLargest;
  EXPECT_FALSE(spendsOps(pastAll, kLargest));
  EXPECT_FALSE(spendsOps(SaturatingCount::pastAnyBudget(), kLargest));
  EXPECT_FALSE(spendsSteps(pastAll.dividedBy(kStepOps), kLargest));
}

// The operations below a step are carried into a charge past 2^64 operations too: 1,000 carried and 2^65 + 24 more are
// 2^55 + 1 steps, spent under a budget of as many and refused under one less.
TEST(CostSaturation, TheCarryJoinsAChargePastTwoToThe64) {
  const auto spends = [](std::uint64_t budget) {
    const Context ctx(Domain(), Budget{.compilation_steps = budget, .decision_steps = budget});
    EXPECT_TRUE(ctx.spend_ops(SaturatingCount(1'000), "a carry").has_value());
    const bool spent = ctx.spend_ops(SaturatingCount(std::uint64_t{1} << 63U) * 4 + 24, "a wide charge").has_value();
    if (spent) {
      EXPECT_EQ(ctx.work_spent(), (std::uint64_t{1} << 55U) + 1);
    }
    return spent;
  };
  expectSpentExactlyWithin(spends, twoTo(55) + Integer(1), "a carry of 1,000 and 2^65 + 24 operations");
}

} // namespace
} // namespace marble::math
