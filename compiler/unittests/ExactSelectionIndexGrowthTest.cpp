#include "ExactSelectionFixedOffers.h"
#include "Select/ExactSelectionIndex.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <functional>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

namespace marble::select::exact_selection {
namespace {

using AlphaAt = std::function<math::Rational(std::size_t)>;

// 1 to `size` (a power of two) in increasing order, or in bit-reversed order: every block of consecutive arrivals then
// spreads over the whole range, the same on every platform.
std::vector<std::size_t> arrivals(std::size_t size, bool shuffled) {
  std::vector<std::size_t> order(size);
  std::ranges::iota(order, std::size_t{0});
  const auto bits = static_cast<unsigned>(std::countr_zero(size));
  for (auto &k : order) {
    std::size_t reversed = 0;
    for (unsigned bit = 0; shuffled && bit < bits; ++bit) {
      reversed |= ((k >> bit) & 1U) << (bits - 1 - bit);
    }
    k = (shuffled ? reversed : k) + 1;
  }
  return order;
}

// Exact rational alphas, every other price equal unless `resources` sets one, offered in increasing order of k or in
// bit-reversed order.
std::vector<Price> tiedAlphaPoints(TargetPricing &prices, FixedCycleOffers &f, std::size_t size, bool shuffled,
                                   const AlphaAt &alphaAt,
                                   const std::function<void(Price &, std::size_t)> &resources = {}) {
  const auto order = arrivals(size, shuffled);
  std::vector<Price> points;
  points.reserve(size);
  for (const auto k : order) {
    const auto alpha = f.exact.number(alphaAt(k));
    points.push_back({.alpha = alpha,
                      .alphaBounds = prices.boundsOf(alpha),
                      .efficient = true,
                      .countsAreExact = true,
                      .positive = true});
    if (resources) {
      resources(points.back(), k);
    }
  }
  return points;
}

// The index visits of offering every point, in turn, to an empty index.
std::uint64_t offerAll(PriceIndex &index, const std::vector<Price> &points, const compiler::ExactSelectionWork &work) {
  const auto before = work.indexVisits;
  for (std::size_t label = 0; label < points.size(); ++label) {
    EXPECT_TRUE(index.offer(label, [&](std::size_t other) -> const Price & { return points[other]; }).has_value());
  }
  return work.indexVisits - before;
}

constexpr std::array kSizes{16U, 32U, 64U, 128U, 256U, 512U, 1024U};

// Work over log² n, for questions that each take O(log² n) visits of the dynamic trees.
std::uint64_t perLogSquared(std::size_t size, std::uint64_t work) {
  const double logSize = std::log2(static_cast<double>(size));
  return static_cast<std::uint64_t>(static_cast<double>(work) / (logSize * logSize));
}

// An asker that reads alpha keeps every distinct alpha. Where the exact alphas fall inside one double enclosure, the
// index still splits them by their exact order, so each offer visits a logarithmic number of nodes: the work is
// near-linear in the labels, whatever order they arrive in.
TEST(ExactSelectionIndexGrowthTest, ExactAlphasInsideOneEnclosureInEitherArrivalOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto natural = [](std::size_t k) { return math::Integer::from_natural(k); };
    const std::array<std::pair<std::string_view, AlphaAt>, 3> families{{
        {"2^80 + k", [&](std::size_t k) { return math::Rational(math::power2(80) + natural(k)); }},
        {"1 + k/2^80",
         [&](std::size_t k) {
           return math::times_prime_power(math::Rational(math::power2(80) + natural(k)), math::Integer(2), -80);
         }},
        {"2^1000 + k", [&](std::size_t k) { return math::Rational(math::power2(1000) + natural(k)); }},
    }};
    for (const auto &[name, alphaAt] : families) {
      for (const bool shuffled : {false, true}) {
        std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
        for (const std::size_t size : kSizes) {
          PriceIndex index(prices, false, false, {.readsAlpha = true});
          const auto points = tiedAlphaPoints(prices, f, size, shuffled, alphaAt);
          ASSERT_TRUE(points.front().alphaBounds) << name;
          ASSERT_EQ(points.front().alphaBounds, points.back().alphaBounds) << name;
          measurements.emplace_back(size, offerAll(index, points, work));
          ASSERT_EQ(index.kept().size(), size) << name;
        }
        checkWorkGrowth(measurements, std::format("{} {}", name, shuffled ? "shuffled" : "ordered"), 1);
      }
    }
  });
}

// At the root alpha is a judged coordinate, compared rather than matched. The same tied enclosures, with fewer qubits
// as alpha grows, are a tradeoff kept whole. Each offer asks two dominance questions of the dynamic trees (one tree per
// power of two of insertions), each answered in O(log² n) visits when the labels arrive in any order: the work over
// log² n is linear in either order.
TEST(ExactSelectionIndexGrowthTest, ExactAlphaTradeoffsInsideOneEnclosureAtTheRoot) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto alphaAt = [](std::size_t k) {
      return math::Rational(math::power2(80) + math::Integer::from_natural(k));
    };
    const auto fewerQubits = [](Price &price, std::size_t k) {
      price.qubits = math::Integer::from_natural(1U << 12U) - math::Integer::from_natural(k);
    };
    for (const bool shuffled : {false, true}) {
      std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
      for (const std::size_t size : kSizes) {
        PriceIndex index(prices, true, false);
        const auto points = tiedAlphaPoints(prices, f, size, shuffled, alphaAt, fewerQubits);
        const double logSize = std::log2(static_cast<double>(size));
        measurements.emplace_back(
            size, static_cast<std::uint64_t>(static_cast<double>(offerAll(index, points, work)) / (logSize * logSize)));
        ASSERT_EQ(index.kept().size(), size);
      }
      checkWorkGrowth(measurements, shuffled ? "root tradeoffs shuffled" : "root tradeoffs ordered", 1);
    }
  });
}

// The same tradeoffs at the root with alphas that are not numbers (2^80 + k·sqrt(2), one enclosure): the trees order
// them exactly and their boxes carry exact ends, so the work over log² n is linear in either order.
TEST(ExactSelectionIndexGrowthTest, TradeoffsOfAlphasThatAreNotNumbersInsideOneEnclosureAtTheRoot) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto base = f.exact.number(math::Rational(math::power2(80)));
    const auto root = f.exact.sqrt(f.number(2));
    for (const bool shuffled : {false, true}) {
      std::vector<std::pair<std::size_t, std::uint64_t>> measurements;
      for (const std::size_t size : kSizes) {
        PriceIndex index(prices, true, false);
        std::vector<Price> points;
        for (const auto k : arrivals(size, shuffled)) {
          const auto alpha = f.exact.add(base, f.exact.mul(f.number(static_cast<int>(k)), root));
          points.push_back({.alpha = alpha,
                            .alphaBounds = prices.boundsOf(alpha),
                            .efficient = true,
                            .countsAreExact = true,
                            .positive = true});
          points.back().qubits = math::Integer::from_natural(1U << 12U) - math::Integer::from_natural(k);
        }
        measurements.emplace_back(size, perLogSquared(size, offerAll(index, points, work)));
        ASSERT_EQ(index.kept().size(), size);
      }
      checkWorkGrowth(measurements,
                      shuffled ? "root tradeoffs not numbers shuffled" : "root tradeoffs not numbers ordered", 1);
    }
  });
}

// Equal exact alphas are one label at an asker that reads alpha, and an alpha that is not a number (an irrational)
// is compared exactly at the leaves: each kept set is the exact one, in either order.
TEST(ExactSelectionIndexGrowthTest, TiedEnclosuresKeepTheExactSetInEitherOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    for (const bool shuffled : {false, true}) {
      PriceIndex index(prices, false, false, {.readsAlpha = true});
      // k and its neighbour give one alpha twice: 32 points, 16 distinct alphas.
      const auto points = tiedAlphaPoints(prices, f, 32, shuffled, [](std::size_t k) {
        return math::Rational(math::power2(80) + math::Integer::from_natural((k + 1) / 2));
      });
      (void)offerAll(index, points, work);
      EXPECT_EQ(index.kept().size(), 16U) << shuffled;
    }
    for (const bool shuffled : {false, true}) {
      PriceIndex index(prices, false, false, {.readsAlpha = true});
      std::vector<Price> points;
      for (const auto k : arrivals(8, shuffled)) {
        // 2^80 + k·sqrt(2): one enclosure, an alpha that is not a number
        const auto alpha = f.exact.add(f.exact.number(math::Rational(math::power2(80))),
                                       f.exact.mul(f.number(static_cast<int>(k)), f.exact.sqrt(f.number(2))));
        points.push_back({.alpha = alpha,
                          .alphaBounds = prices.boundsOf(alpha),
                          .efficient = true,
                          .countsAreExact = true,
                          .positive = true});
      }
      (void)offerAll(index, points, work);
      EXPECT_EQ(index.kept().size(), 8U) << shuffled;
    }
  });
}

// Numbers and an irrational inside one enclosure: the trees order the tied projections one way (numbers first, in
// their exact order), so every member stays a reachable leaf, whatever order the four arrive in. At 2^60 the four
// differ in width too; at 2^80 they differ only in alpha and are all found below the greatest. Their own enclosures are
// exact (a number's is its point, the irrational's its ball), so the one they share is given: the least lower end to
// the greatest upper end of theirs, as a double's enclosure that cannot tell them apart would be.
TEST(ExactSelectionIndexGrowthTest, NumbersAndAnIrrationalInOneEnclosureKeepEveryLeafInEveryArrivalOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto never = [](std::size_t) { return false; };
    const auto near = [&](int exponent, int offset) {
      return f.exact.number(math::Rational(math::power2(exponent) + math::Integer(offset)));
    };
    const auto nearSqrt2 = [&](int exponent) {
      return f.exact.add(f.exact.number(math::Rational(math::power2(exponent))), f.exact.sqrt(f.number(2)));
    };
    const std::array at60{near(60, 3), nearSqrt2(60), near(60, 1), near(60, 4)};
    const std::array at80{near(80, 2), nearSqrt2(80), near(80, 1), near(80, 3)};
    for (const auto *chosen : {&at60, &at80}) {
      const auto &values = *chosen;
      const bool widths = chosen == &at60;
      std::optional<Enclosure> enclosure;
      for (const auto alpha : values) {
        const auto own = prices.boundsOf(alpha);
        ASSERT_TRUE(own);
        enclosure = enclosure
                        ? Enclosure{std::min(enclosure->first, own->first), std::max(enclosure->second, own->second)}
                        : *own;
      }
      ASSERT_TRUE(enclosure->first < enclosure->second);
      std::array<std::size_t, 4> order{0, 1, 2, 3};
      do {
        PriceIndex index(prices, false, false, {.readsAlpha = true});
        std::vector<Price> points;
        for (const std::size_t id : order) {
          points.push_back({.alpha = values[id],
                            .alphaBounds = enclosure,
                            .efficient = true,
                            .countsAreExact = true,
                            .positive = true});
          if (widths) {
            points.back().width = math::Integer::from_natural(id + 1);
          }
          ASSERT_TRUE(index.retain(points.size() - 1, points.back(), never, never));
        }
        const Price greatest{.alpha = values.back(),
                             .alphaBounds = enclosure,
                             .efficient = true,
                             .countsAreExact = true,
                             .positive = true};
        for (std::size_t label = 0; label < points.size(); ++label) {
          const auto only = [label](std::size_t other) { return other == label; };
          EXPECT_TRUE(index.findDominator(points[label], only)) << label << " " << ::testing::PrintToString(order);
          if (!widths) {
            EXPECT_TRUE(index.findDominator(greatest, only)) << label << " " << ::testing::PrintToString(order);
          }
        }
      } while (std::ranges::next_permutation(order).found);
    }
  });
}

// One exact alpha shared by n members that trade one count against another (width against ancillas at 2^80 + 1, cost
// against width at 1/3, neither alpha a double): all n are kept. The value's members sit in trees of their own over
// the other coordinates (one tree per power of two of insertions), so each dominance question takes O(log² n) visits
// in any arrival order, and an offer that covers them all retires them through those trees. The index's work over
// log² n, rebuilds and the retirement included, is linear in either order (as the tradeoffs at the root above).
TEST(ExactSelectionIndexGrowthTest, OneExactAlphaWithManyIncomparablePricesInEitherArrivalOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto never = [](std::size_t) { return false; };
    const auto natural = [](std::size_t k) { return math::Integer::from_natural(k); };
    for (const bool shuffled : {false, true}) {
      std::vector<std::pair<std::size_t, std::uint64_t>> retained;
      std::vector<std::pair<std::size_t, std::uint64_t>> offered;
      for (const std::size_t n : kSizes) {
        const auto alpha = f.exact.number(math::Rational(math::power2(80) + math::Integer(1)));
        const auto range = prices.boundsOf(alpha);
        ASSERT_TRUE(range && range->first < range->second);
        PriceIndex index(prices, false, false, {.readsAlpha = true});
        const auto before = work.indexVisits;
        for (const auto rank : arrivals(n, shuffled)) {
          Price point{
              .alpha = alpha, .alphaBounds = range, .efficient = true, .countsAreExact = true, .positive = true};
          point.width = natural(rank);
          point.ancillas = natural(n + 1 - rank);
          EXPECT_TRUE(index.retain(rank, point, never, never));
        }
        ASSERT_EQ(index.kept().size(), n);
        const Price winner{
            .alpha = alpha, .alphaBounds = range, .efficient = true, .countsAreExact = true, .positive = true};
        EXPECT_TRUE(index.retain(n + 1, winner, never, [](std::size_t) { return true; }));
        retained.emplace_back(n, perLogSquared(n, work.indexVisits - before));
        ASSERT_EQ(index.kept(), llvm::SmallVector<std::size_t>{n + 1});
        EXPECT_FALSE(index.retain(n + 2, winner, [n](std::size_t other) { return other == n + 1; }, never));

        PriceIndex third(prices, false, false, {.readsAlpha = true});
        const auto points = tiedAlphaPoints(
            prices, f, n, shuffled, [](std::size_t) { return *math::Rational::fraction(1, 3); },
            [&](Price &price, std::size_t k) {
              price.cost = natural(k);
              price.width = natural(n + 1 - k);
            });
        ASSERT_TRUE(points.front().alphaBounds &&
                    points.front().alphaBounds->first < points.front().alphaBounds->second);
        offered.emplace_back(n, perLogSquared(n, offerAll(third, points, work)));
        EXPECT_EQ(third.kept().size(), n);
      }
      checkWorkGrowth(retained, shuffled ? "one alpha, width and ancillas, shuffled" : "one alpha, width and ancillas",
                      1);
      checkWorkGrowth(offered, shuffled ? "one alpha, cost and width, shuffled" : "one alpha, cost and width", 1);
    }
  });
}

// An asker that reads alpha keeps every distinct alpha: alphas that are not numbers inside one double enclosure (2^100
// + sqrt(2) + k, and 2^100 + k·sqrt(2)) with every other price equal are told apart by their exact order, each value's
// members in trees of their own, so each offer visits a polylogarithmic number of nodes in either arrival order.
TEST(ExactSelectionIndexGrowthTest, AlphasThatAreNotNumbersInsideOneEnclosureInEitherArrivalOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto base = f.exact.number(math::Rational(math::power2(100)));
    const auto root = f.exact.sqrt(f.number(2));
    const std::array<std::pair<std::string_view, std::function<math::XId(std::size_t)>>, 2> families{{
        {"2^100 + sqrt(2) + k",
         [&](std::size_t k) { return f.exact.add(f.exact.add(base, root), f.number(static_cast<int>(k))); }},
        {"2^100 + k sqrt(2)",
         [&](std::size_t k) { return f.exact.add(base, f.exact.mul(f.number(static_cast<int>(k)), root)); }},
    }};
    for (const auto &[name, alphaAt] : families) {
      const auto enclosure = prices.boundsOf(alphaAt(1));
      ASSERT_TRUE(enclosure && enclosure->first < enclosure->second) << name;
      for (const bool shuffled : {false, true}) {
        std::vector<std::pair<std::size_t, std::uint64_t>> retained;
        std::vector<std::pair<std::size_t, std::uint64_t>> offered;
        for (const std::size_t n : kSizes) {
          std::vector<Price> points;
          for (const std::size_t k : arrivals(n, shuffled)) {
            points.push_back({.alpha = alphaAt(k),
                              .alphaBounds = prices.boundsOf(alphaAt(k)),
                              .efficient = true,
                              .countsAreExact = true,
                              .positive = true});
            ASSERT_EQ(points.back().alphaBounds, enclosure) << name;
          }
          PriceIndex kept(prices, false, false, {.readsAlpha = true});
          const auto never = [](std::size_t) { return false; };
          const auto before = work.indexVisits;
          for (std::size_t label = 0; label < points.size(); ++label) {
            ASSERT_TRUE(kept.retain(label, points[label], never, never));
          }
          retained.emplace_back(n, perLogSquared(n, work.indexVisits - before));
          ASSERT_EQ(kept.kept().size(), n);
          PriceIndex compared(prices, false, false, {.readsAlpha = true});
          offered.emplace_back(n, perLogSquared(n, offerAll(compared, points, work)));
          ASSERT_EQ(compared.kept().size(), n);
        }
        checkWorkGrowth(retained, std::format("{} retained{}", name, shuffled ? ", shuffled" : ""), 1);
        checkWorkGrowth(offered, std::format("{} offered{}", name, shuffled ? ", shuffled" : ""), 1);
      }
    }
  });
}

// One value written two ways (2^100 + 1/(sqrt(2) - 1) and 2^100 + sqrt(2) + 1, equal by exact arithmetic, not by
// their form) is one value to an asker that reads alpha: the second offer, in either order, meets the first; with
// values that differ beside them, the exact set is kept.
TEST(ExactSelectionIndexGrowthTest, OneAlphaWrittenTwoWaysIsOneValueInEitherOrder) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto base = f.exact.number(math::Rational(math::power2(100)));
    const auto root = f.exact.sqrt(f.number(2));
    const auto quotient = f.exact.add(base, f.exact.quotient(f.number(1), f.exact.sub(root, f.number(1))));
    const auto sum = f.exact.add(f.exact.add(base, root), f.number(1));
    ASSERT_NE(quotient, sum);
    std::vector<math::XId> others;
    for (int k = 2; k <= 6; ++k) {
      others.push_back(f.exact.add(f.exact.add(base, root), f.number(k)));
    }
    for (const bool quotientFirst : {true, false}) {
      std::vector<Price> points;
      for (const auto alpha : quotientFirst ? std::vector{quotient, others[0], others[1], sum, others[2]}
                                            : std::vector{sum, others[3], quotient, others[4], others[0]}) {
        points.push_back({.alpha = alpha,
                          .alphaBounds = prices.boundsOf(alpha),
                          .efficient = true,
                          .countsAreExact = true,
                          .positive = true});
      }
      PriceIndex index(prices, false, false, {.readsAlpha = true});
      (void)offerAll(index, points, work);
      EXPECT_EQ(index.kept().size(), 4U) << quotientFirst;
    }
  });
}

// A refused charge stops the index where it is. Every visit is charged before it is made: under an allowance of no
// whole step (less than one step's operations of room), a retain among more members than that room visits fewer
// members than the room holds, rebuilds nothing, keeps nothing new and reports it kept nothing, at an asker that reads
// alpha and at the root, over members whose alpha is a number or is not; once work is left again it goes on whole.
TEST(ExactSelectionIndexGrowthTest, ARefusedChargeStopsTheWalkAndTheRebuild) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto big = f.exact.number(math::Rational(math::power2(100)));
    const std::array alphas{f.exact.number(math::Rational(math::power2(100) + math::Integer(1))),
                            f.exact.add(big, f.exact.sqrt(f.number(2)))};
    const auto never = [](std::size_t) { return false; };
    // equal members, which no box tells apart: each walk would visit about twice as many nodes
    constexpr std::size_t kMembers = math::kStepOps;
    for (const auto alpha : alphas) {
      const Price point{.alpha = alpha,
                        .alphaBounds = prices.boundsOf(alpha),
                        .efficient = true,
                        .countsAreExact = true,
                        .positive = true};
      for (const bool matching : {false, true}) {
        PriceIndex index(prices, !matching, false, {.readsAlpha = matching});
        for (std::size_t label = 0; label < kMembers; ++label) {
          ASSERT_TRUE(index.retain(label, point, never, never));
        }
        const auto before = work.indexVisits;
        std::size_t visited = 0;
        const auto counted = [&](std::size_t) {
          ++visited;
          return false;
        };
        {
          const math::MeterScope limit(f.exact.context(), math::ScopeKind::decision, 0);
          EXPECT_FALSE(index.retain(kMembers, point, counted, counted));
          EXPECT_TRUE(limit.stopped());
        }
        EXPECT_LT(work.indexVisits - before, math::kStepOps);
        EXPECT_LE(visited, work.indexVisits - before);
        EXPECT_EQ(index.kept().size(), kMembers);
        EXPECT_TRUE(index.retain(kMembers, point, never, never));
        EXPECT_EQ(index.kept().size(), kMembers + 1);
      }
    }
  });
}

// A refusal met while a retain's rebuilds are charged changes nothing: the members it would remove stay, each found
// where it was. The allowance that lets the covering offer's walks finish and refuses its rebuilds is found by trying
// allowances in turn, never measured here.
TEST(ExactSelectionIndexGrowthTest, ARefusalAtTheRebuildChangesNothing) {
  withFixedOffers([](FixedCycleOffers &f) {
    compiler::ExactSelectionWork work;
    const math::Names targets;
    TargetPricing prices(f.selector, f.combine, f.seeded, 0, targets, work);
    const auto alpha = f.exact.add(f.exact.number(math::Rational(math::power2(100))), f.exact.sqrt(f.number(2)));
    const auto range = prices.boundsOf(alpha);
    const auto never = [](std::size_t) { return false; };
    constexpr std::size_t kMembers = 1024;
    const auto filled = [&](PriceIndex &index) {
      for (std::size_t rank = 1; rank <= kMembers; ++rank) {
        Price point{.alpha = alpha, .alphaBounds = range, .efficient = true, .countsAreExact = true, .positive = true};
        point.width = math::Integer::from_natural(rank);
        point.ancillas = math::Integer::from_natural(kMembers + 1 - rank);
        ASSERT_TRUE(index.retain(rank, point, never, never));
      }
    };
    const Price winner{
        .alpha = alpha, .alphaBounds = range, .efficient = true, .countsAreExact = true, .positive = true};
    bool refusedAtTheRebuild = false;
    for (std::uint64_t steps = 0; steps < kMembers && !refusedAtTheRebuild; ++steps) {
      PriceIndex index(prices, false, false, {.readsAlpha = true});
      filled(index);
      std::size_t removalsAsked = 0;
      const auto removes = [&](std::size_t) {
        ++removalsAsked;
        return true;
      };
      std::optional<llvm::SmallVector<std::size_t>> removed;
      bool stopped = false;
      {
        const math::MeterScope limit(f.exact.context(), math::ScopeKind::decision, steps);
        removed = index.retain(0, winner, never, removes);
        stopped = limit.stopped();
      }
      if (!stopped) {
        EXPECT_TRUE(removed);
        EXPECT_EQ(index.kept(), llvm::SmallVector<std::size_t>{0});
        break;
      }
      EXPECT_FALSE(removed);
      ASSERT_EQ(index.kept().size(), kMembers);
      refusedAtTheRebuild = removalsAsked == kMembers;
      // every member is still found where it was
      for (std::size_t rank = 1; rank <= kMembers; ++rank) {
        Price point{.alpha = alpha, .alphaBounds = range, .efficient = true, .countsAreExact = true, .positive = true};
        point.width = math::Integer::from_natural(rank);
        point.ancillas = math::Integer::from_natural(kMembers + 1 - rank);
        EXPECT_FALSE(index.retain(kMembers + rank, point, [rank](std::size_t other) { return other == rank; }, never));
      }
      if (refusedAtTheRebuild) {
        const auto before = index.kept();
        auto retried = index.retain(0, winner, never, removes);
        ASSERT_TRUE(retried);
        marble::sort(*retried);
        EXPECT_EQ(*retried, before);
        EXPECT_EQ(index.kept(), llvm::SmallVector<std::size_t>{0});
      }
    }
    EXPECT_TRUE(refusedAtTheRebuild);
  });
}

} // namespace
} // namespace marble::select::exact_selection
