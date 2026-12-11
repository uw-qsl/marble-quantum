// The exact Fourier transform's tally (Construct/FourierTally.h) against a loop that counts each
// gadget at its own constant for every j < a: equal slot for slot at every odd K below 100 and a up to 40, and at
// longer a and larger K. Its work flat in a (a = 2^10 … 2^100, past the order of 2 mod K), charged as it runs (a meter
// stops a walk of 5·10^8 steps within its budget), and the lemma at N = K·2^m counted at m = 2^100, N past the bits
// budget, in steps flat in m.

#include <algorithm>
#include <numeric>

#include <gtest/gtest.h>

#include "Construct/Fourier.h"
#include "Construct/FourierTally.h"
#include "Select/Inventory.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactExpr.h"

namespace marble::compile::testing {
namespace {

using construct::FourierSlot;
using math::Integer;

Integer mod(const Integer &v, const Integer &m) { return math::denotation::mod(v, m); }
std::size_t at(FourierSlot s) { return static_cast<std::size_t>(s); }

// The reference loop: N = 2^a·K, each gadget at its own constant, every j < a; and the odd part's twist u:
// P_in's product by u·2^a mod K, also at a = 0, and its additions of u·2^j.
std::vector<Integer> byLoop(const Integer &k, std::uint64_t a, const Integer &u = Integer(1)) {
  std::vector<Integer> slots(construct::kFourierSlots, Integer(0));
  const auto gadget = [&](const construct::FourierGates &g, unsigned held, FourierSlot slot) {
    const std::size_t first = held == 0 ? 0 : 3;
    slots[first] += g.ands;
    slots[first + 1] += g.xs;
    slots[first + 2] += g.cnots;
    slots[at(slot)] = std::max(slots[at(slot)], g.carries + Integer(1));
  };
  if (k == Integer(1)) {
    return slots;
  }
  const Integer twoA = math::power2(a);
  const std::uint64_t n = math::register_width(k);
  const auto addModulus = [&](const Integer &c, FourierSlot slot) {
    const Integer reduced = mod(c, k);
    if (!reduced.is_zero()) {
      gadget(construct::fourierModularAdder(n, reduced, k), 1, slot);
    }
  };
  const Integer c = mod(u * twoA, k);
  if (c != Integer(1)) {
    const Integer inverse = *circuit::inverseModuloIfUnit(c, k);
    for (std::uint64_t j = 0; j < n; ++j) {
      addModulus(c * math::power2(j), FourierSlot::multiplyIn);
    }
    for (std::uint64_t j = 0; j < n; ++j) {
      addModulus(-(inverse * math::power2(j)), FourierSlot::multiplyIn);
    }
    slots[at(FourierSlot::swaps)] += Integer(static_cast<std::int64_t>(n));
  }
  if (a > 0) {
    for (std::uint64_t j = 0; j < a; ++j) {
      addModulus(u * math::power2(j), FourierSlot::addIn);
    }
    const Integer product = mod(k, twoA);
    if (product != Integer(1)) {
      const Integer inverse = *circuit::inverseModuloIfUnit(product, twoA);
      for (std::uint64_t j = 0; j < a; ++j) {
        gadget(construct::fourierControlledAdder(a, mod(product * math::power2(j), twoA)), 0, FourierSlot::multiplyOut);
      }
      for (std::uint64_t j = 0; j < a; ++j) {
        gadget(construct::fourierControlledAdder(a, mod(-(inverse * math::power2(j)), twoA)), 0,
               FourierSlot::multiplyOut);
      }
      slots[at(FourierSlot::swaps)] += Integer(static_cast<std::int64_t>(a));
    }
    const Integer unit = *circuit::inverseModuloIfUnit(twoA, k);
    for (std::uint64_t j = 0; j < a; ++j) {
      addModulus(-(unit * math::power2(j)), FourierSlot::addOut);
    }
  }
  for (int round = 0; round < 3; ++round) {
    for (std::uint64_t j = 0; j < n; ++j) {
      addModulus(-math::power2(j), FourierSlot::estimate);
      addModulus(math::power2(j), FourierSlot::estimate);
    }
  }
  const Integer wrap = math::power2(2 * n);
  for (int decode = 0; decode < 6; ++decode) {
    for (std::uint64_t j = 0; j < n; ++j) {
      const Integer add = k * math::power2(j);
      gadget(construct::fourierControlledAdder(2 * n, mod(add, wrap)), 0, FourierSlot::accumulate);
      gadget(construct::fourierControlledAdder(2 * n, mod(wrap - add, wrap)), 0, FourierSlot::accumulate);
    }
  }
  return slots;
}

std::string text(const std::vector<Integer> &slots) {
  std::string out;
  for (const Integer &v : slots) {
    out += v.text() + " ";
  }
  return out;
}

// The tally at K, a, u, which no input makes find a fault of its own: nullopt where it declines.
std::optional<construct::FourierTally> tallyWithoutFault(const Integer &k, const Integer &a, const Integer &u,
                                                         const math::Context &ctx) {
  std::expected<std::optional<construct::FourierTally>, math::Error> tally = construct::fourierConstants(k, a, u, ctx);
  EXPECT_TRUE(tally.has_value()) << (tally ? "" : tally.error().message);
  return tally ? *std::move(tally) : std::nullopt;
}

// The tally and the loop at K, a, u, slot for slot.
void expectAsTheLoop(const Integer &k, std::uint64_t a, const Integer &u = Integer(1)) {
  const math::Context ctx;
  const std::optional<construct::FourierTally> got =
      tallyWithoutFault(k, Integer(static_cast<std::int64_t>(a)), u, ctx);
  ASSERT_TRUE(got.has_value()) << k.text() << ", " << a << ", " << u.text();
  const std::vector<Integer> want = byLoop(k, a, mod(u, k));
  EXPECT_TRUE(got->slots == want) << "K = " << k.text() << ", a = " << a << ", u = " << u.text() << "\n  tally "
                                  << text(got->slots) << "\n  loop  " << text(want);
}

// Every odd K below 100 at every a up to 40: the order d of 2 mod K above a, equal to it, below it and dividing it;
// K ≡ 1 mod 2^a (no product by K mod 2^a) and not; 2^a ≡ 1 mod K (no product by 2^a mod K) and not.
TEST(FourierTallyTest, EachSlotIsTheLoops) {
  for (std::int64_t k = 1; k < 100; k += 2) {
    for (std::uint64_t a = 0; a <= 40; ++a) {
      expectAsTheLoop(Integer(k), a);
    }
  }
}

// The twist u, a unit mod K (−1, 2, 3, 5 and K − 2 where prime to K), at a = 0 (a product by u alone) and past it.
TEST(FourierTallyTest, EachSlotIsTheLoopsUnderATwist) {
  for (std::int64_t k = 3; k < 60; k += 2) {
    for (const std::int64_t u : std::vector<std::int64_t>{-1, 2, 3, 5, k - 2}) {
      if (std::gcd(u < 0 ? -u : u, k) != 1) {
        continue;
      }
      for (std::uint64_t a = 0; a <= 12; ++a) {
        expectAsTheLoop(Integer(k), a, Integer(u));
      }
    }
  }
  const math::Context ctx; // no unit: not a transform
  EXPECT_FALSE(tallyWithoutFault(Integer(9), Integer(2), Integer(3), ctx).has_value());
}

// a past a limb and past the orders (3: 2, 1001: 60, 4095: 12, 65537: 32), a few classes over or short; K past a limb
// (2^61 − 1, of order 61; 3^41).
TEST(FourierTallyTest, LongerAAndLargerK) {
  const std::vector<Integer> ks{Integer(3),
                                Integer(5),
                                Integer(21),
                                Integer(1001),
                                Integer(4095),
                                Integer(65537),
                                math::power2(61) - Integer(1),
                                *Integer::from_decimal("36472996377170786403")};
  for (const Integer &k : ks) {
    for (const std::uint64_t a : {60, 61, 63, 64, 65, 120, 127, 128, 129, 183, 200}) {
      expectAsTheLoop(k, a);
    }
  }
}

// The meter's steps of the tally at a = 2^b, b = 10, 20, 40 and 100: flat in a, the orders of 2 (2 for 3, 60 for
// 1001, 61 for 2^61 − 1, 200 for 2^200 − 1) below every a; within twice the steps at 2^10 (the counts' limbs) and a
// step a bit of a (2^a mod K's squarings), where a loop over j < a takes a·b·limbs. The swaps and P_out's stretch are
// a itself.
TEST(FourierTallyTest, ItsWorkIsFlatInA) {
  const std::vector<Integer> ks{Integer(3), Integer(1001), math::power2(61) - Integer(1),
                                math::power2(200) - Integer(1)};
  const std::vector<std::uint64_t> exponents{10, 20, 40, 100};
  for (const Integer &k : ks) {
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : exponents) {
      const math::Context ctx;
      const Integer a = math::power2(bits);
      const std::uint64_t before = ctx.work_spent();
      const std::optional<construct::FourierTally> tally = tallyWithoutFault(k, a, Integer(1), ctx);
      steps.push_back(ctx.work_spent() - before);
      ASSERT_TRUE(tally.has_value()) << k.text() << " at 2^" << bits;
      EXPECT_EQ(tally->slots[at(FourierSlot::multiplyOut)], a);
      EXPECT_TRUE(tally->slots[at(FourierSlot::swaps)] >= a);
      EXPECT_TRUE(tally->slots[at(FourierSlot::swaps)] <= a + Integer(static_cast<std::int64_t>(k.bits())));
    }
    for (std::size_t i = 0; i < steps.size(); ++i) {
      EXPECT_LE(steps[i], (2 * steps.front()) + exponents[i]) << k.text() << ": " << ::testing::PrintToString(steps);
    }
  }
  // K = 3: P_in's 2^a mod 3 is 1 (no product); every addition's class counted 2^99 times
  const math::Context ctx;
  const Integer a = math::power2(100);
  const std::optional<construct::FourierTally> three = tallyWithoutFault(Integer(3), a, Integer(1), ctx);
  ASSERT_TRUE(three.has_value());
  EXPECT_EQ(three->slots[at(FourierSlot::swaps)], a);
  EXPECT_EQ(three->slots[at(FourierSlot::multiplyIn)], Integer(0));
}

// A walk the meter stops as it runs: K = 10^9 + 7, the order of 2 (5·10^8 + 3) below a = 2^100, in a scope of 10^3
// steps, charged to the meter around it: nothing, and no more than the scope's steps spent.
TEST(FourierTallyTest, TheMeterStopsALongWalk) {
  constexpr std::uint64_t kAllowed = 1000;
  math::Context ctx;
  const std::uint64_t before = ctx.work_spent();
  {
    const math::MeterScope scope(ctx, math::ScopeKind::decision, kAllowed);
    EXPECT_FALSE(tallyWithoutFault(Integer(1'000'000'007), math::power2(100), Integer(1), ctx).has_value());
    EXPECT_TRUE(scope.refusal().has_value());
  }
  EXPECT_LE(ctx.work_spent() - before, kAllowed + 1);
}

// Not a size: K negative or even, a negative; K of 0 or 1 (N = 0, a power of 2): no gadget.
TEST(FourierTallyTest, ItsDomain) {
  const math::Context ctx;
  EXPECT_FALSE(tallyWithoutFault(Integer(-3), Integer(1), Integer(1), ctx).has_value());
  EXPECT_FALSE(tallyWithoutFault(Integer(6), Integer(1), Integer(1), ctx).has_value());
  EXPECT_FALSE(tallyWithoutFault(Integer(3), Integer(-1), Integer(1), ctx).has_value());
  for (const std::int64_t k : {0, 1}) {
    const std::optional<construct::FourierTally> none = tallyWithoutFault(Integer(k), Integer(5), Integer(1), ctx);
    ASSERT_TRUE(none.has_value());
    EXPECT_TRUE(std::ranges::all_of(none->slots, [](const Integer &v) { return v.is_zero(); }));
  }
}

// The lemma at N = K·2^m, m = 2^10, 2^20, 2^40 and 2^100 (N an open power past the bits budget from m = 2^24): its
// T, R and ANDs numbers at each, the tally read at K and a = m, never at N; its steps from m = 2^40 on flat (below it N
// is a number, its m bits read by tz and the quotient).
TEST(FourierTallyTest, TheLemmaReadsKAndA) {
  for (const std::int64_t k : {3, 1001}) {
    std::vector<std::uint64_t> steps;
    for (const std::uint64_t bits : {10, 20, 40, 100}) {
      math::Context ctx;
      math::Formulas formulas;
      math::ExactExprs x(ctx, formulas);
      const math::XId n = x.mul(x.number(math::Rational(k)),
                                x.pow(x.number(math::Rational(2)), x.number(math::Rational(math::power2(bits)))));
      const std::uint64_t before = ctx.work_spent();
      const std::expected<select::Inventory, math::Error> inventory = construct::fourierInventory(x, n, 0, Integer(1));
      ASSERT_TRUE(inventory.has_value()) << inventory.error().message;
      const select::GateCost cost = select::costOf(x, *inventory, 0);
      steps.push_back(ctx.work_spent() - before);
      for (const math::XId c : {cost.t, cost.r, cost.ands}) {
        EXPECT_TRUE(x.rational(c).has_value()) << k << " at 2^" << bits << ": " << x.text(c).substr(0, 200);
      }
    }
    EXPECT_LE(steps[3], (2 * steps[2]) + 1) << k << ": " << ::testing::PrintToString(steps);
  }
}

} // namespace
} // namespace marble::compile::testing
