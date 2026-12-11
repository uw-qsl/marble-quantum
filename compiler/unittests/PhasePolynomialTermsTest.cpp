// The terms of a phase polynomial at a size (Construct/PhasePolynomialTerms.h). The two exact ways and the chosen one
// make the visits of the definition taken directly (P's values over the integers at the points of a set's subsets),
// set for set and in the same order: for products of factors and sums of monomials, one to three components, moduli
// that are powers of two, odd, and neither, degrees below and above the register's width. The chosen way's work is
// linear in a product's factors and logarithmic in an exponent on a small register, and proportional to the sets on a
// wide one (never a set's subsets again for each set, the fault of the first factored pricing).

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "Construct/PhasePolynomialTerms.h"
#include "marble/math/CompilationStop.h"
#include "marble/math/Denotation.h"
#include "marble/math/Integer.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::compile::testing {
namespace {

using construct::PhaseMonomial;
using construct::PhasePolynomial;
using math::Integer;

using Way = bool (*)(llvm::ArrayRef<std::uint32_t>, const PhasePolynomial &, const Integer &, const math::Context &,
                     construct::PhaseTermVisitor);
// A visit: the set's bits and its numerator in decimal.
using Visit = std::pair<std::vector<std::uint32_t>, std::string>;

TEST(PhasePolynomialTerms, AStopRequestedByAVisitorEndsBothEnumerations) {
  for (const Way way : {&construct::forEachPhaseTermFromPointValues, &construct::forEachPhaseTermBySetWalk}) {
    for (const auto reason : {math::CompilationStop::Reason::interrupt, math::CompilationStop::Reason::memory}) {
      const math::Context context;
      math::CompilationStop stop;
      const auto previous = math::compilation_stop_of_this_thread();
      math::set_compilation_stop_of_this_thread(&stop);
      const llvm::scope_exit restore([&] { math::set_compilation_stop_of_this_thread(previous); });
      const PhasePolynomial polynomial{.monomials = {{.exponents = {1}, .coefficient = Integer(1)}}};
      unsigned visited = 0;
      const bool finished = way({4}, polynomial, Integer(17), context, [&](auto, const Integer &) {
        ++visited;
        stop.request(reason, {});
        return true;
      });
      EXPECT_FALSE(finished);
      EXPECT_EQ(visited, 1U);
      EXPECT_TRUE(stop.answered());
      const auto &fault = context.meter_refusal();
      ASSERT_TRUE(fault.has_value());
      EXPECT_EQ(fault->outside_stop, reason == math::CompilationStop::Reason::interrupt ? math::OutsideStop::interrupt
                                                                                        : math::OutsideStop::memory);
    }
  }
}

std::vector<Visit> visitsOf(Way way, const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial,
                            const Integer &modulus, const math::Context &ctx) {
  std::vector<Visit> visits;
  EXPECT_TRUE(way(widths, polynomial, modulus, ctx, [&](llvm::ArrayRef<std::uint32_t> bits, const Integer &n) {
    visits.emplace_back(std::vector<std::uint32_t>(bits.begin(), bits.end()), n.text());
    return true;
  }));
  return visits;
}

// P over the integers at a point, one coordinate a component.
Integer valueOverTheIntegers(const PhasePolynomial &polynomial, const std::vector<std::uint64_t> &point) {
  if (!polynomial.factorOffsets.empty()) {
    Integer product(polynomial.productIsNegated ? -1 : 1);
    for (const Integer &offset : polynomial.factorOffsets) {
      product *= Integer::from_natural(point.front()) + offset;
    }
    return product;
  }
  Integer value(0);
  for (const PhaseMonomial &monomial : polynomial.monomials) {
    Integer term = monomial.coefficient;
    for (std::size_t c = 0; c < point.size(); ++c) {
      term *= *math::pow(Integer::from_natural(point[c]), monomial.exponents[c], math::Budget{});
    }
    value += term;
  }
  return value;
}

// The definition, sharing nothing with either way: n_S is the sum over S's subsets U of (−1)^|S \ U|·P(the point
// whose bits are U), reduced mod |M|; the sets with a numerator that is not 0, sorted into the stated order (the
// components in turn, a component's bits as an ascending list, a list before the lists that extend it).
std::vector<Visit> byTheDefinition(const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial,
                                   const Integer &modulus) {
  if (modulus.is_zero()) {
    return {};
  }
  std::uint32_t total = 0;
  for (const std::uint32_t width : widths) {
    total += width;
  }
  const std::uint64_t points = std::uint64_t{1} << total;
  std::vector<Integer> values;
  for (std::uint64_t at = 0; at < points; ++at) {
    std::vector<std::uint64_t> point;
    std::uint32_t first = 0;
    for (const std::uint32_t width : widths) {
      point.push_back((at >> first) & ((std::uint64_t{1} << width) - 1));
      first += width;
    }
    values.push_back(valueOverTheIntegers(polynomial, point));
  }
  struct Found {
    std::vector<std::vector<std::uint32_t>> bitsOfEachComponent; // the order's key
    Visit visit;
  };
  std::vector<Found> found;
  for (std::uint64_t set = 1; set < points; ++set) {
    Integer n(0);
    for (std::uint64_t subset = set;; subset = (subset - 1) & set) {
      const bool odd = (std::popcount(set) - std::popcount(subset)) % 2 == 1;
      n += odd ? -values[subset] : values[subset];
      if (subset == 0) {
        break;
      }
    }
    n = math::denotation::mod(n, math::abs(modulus));
    if (n.is_zero()) {
      continue;
    }
    Found entry;
    std::uint32_t first = 0;
    for (const std::uint32_t width : widths) {
      entry.bitsOfEachComponent.emplace_back();
      for (std::uint32_t bit = 0; bit < width; ++bit) {
        if (((set >> (first + bit)) & 1U) != 0) {
          entry.bitsOfEachComponent.back().push_back(bit);
          entry.visit.first.push_back(first + bit);
        }
      }
      first += width;
    }
    entry.visit.second = n.text();
    found.push_back(std::move(entry));
  }
  marble::sort(found, {}, &Found::bitsOfEachComponent);
  std::vector<Visit> visits;
  visits.reserve(found.size());
  for (Found &entry : found) {
    visits.push_back(std::move(entry.visit));
  }
  return visits;
}

std::string shown(const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial, const Integer &modulus) {
  std::string text = "widths " + ::testing::PrintToString(widths) + ", M = " + modulus.text() + ", P = ";
  if (!polynomial.factorOffsets.empty()) {
    text += polynomial.productIsNegated ? "-" : "";
    for (const Integer &offset : polynomial.factorOffsets) {
      text += "(x + " + offset.text() + ")";
    }
    return text;
  }
  for (const PhaseMonomial &monomial : polynomial.monomials) {
    text += " + " + monomial.coefficient.text() + "·x^" + ::testing::PrintToString(monomial.exponents);
  }
  return text;
}

void expectEveryWayIsTheDefinition(const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial,
                                   const Integer &modulus) {
  const std::vector<Visit> want = byTheDefinition(widths, polynomial, modulus);
  const std::string what = shown(widths, polynomial, modulus);
  EXPECT_EQ(visitsOf(construct::forEachPhaseTermBySetWalk, widths, polynomial, modulus, math::Context()), want)
      << "the walk of the sets: " << what;
  EXPECT_EQ(visitsOf(construct::forEachPhaseTermFromPointValues, widths, polynomial, modulus, math::Context()), want)
      << "the values at every point: " << what;
  EXPECT_EQ(visitsOf(construct::forEachPhaseTerm, widths, polynomial, modulus, math::Context()), want)
      << "the chosen way: " << what;
}

std::vector<Integer> moduli() {
  return {Integer(1),    Integer(2),  Integer(3),   Integer(4),       Integer(6),
          Integer(8),    Integer(12), Integer(16),  Integer(-64),     Integer(1000),
          Integer(3072), Integer(-9), Integer(125), math::power2(70), math::power2(70) + Integer(1)};
}

PhasePolynomial productOf(std::vector<Integer> offsets, bool negated = false) {
  return PhasePolynomial{.monomials = {}, .factorOffsets = std::move(offsets), .productIsNegated = negated};
}

TEST(PhasePolynomialTerms, AProductOfFactorsHasTheDefinitionsTermsByEveryWay) {
  // NOLINTNEXTLINE(bugprone-random-generator-seed): a fixed seed is the point, the same cases on every platform
  std::mt19937 random(20261123);
  for (const Integer &modulus : moduli()) {
    for (std::uint32_t width = 1; width <= 6; ++width) {
      for (const std::uint32_t factors : {1U, 2U, 3U, 5U, 9U}) {
        std::vector<Integer> offsets;
        offsets.reserve(factors);
        for (std::uint32_t k = 0; k < factors; ++k) { // offsets below |M| as the arguments give them, 0 among them
          offsets.push_back(math::denotation::mod(Integer(static_cast<std::int64_t>(random() % 4096)) *
                                                      Integer(static_cast<std::int64_t>(random() % 3)),
                                                  math::abs(modulus)));
        }
        expectEveryWayIsTheDefinition({width}, productOf(std::move(offsets), random() % 2 == 1), modulus);
      }
    }
  }
}

TEST(PhasePolynomialTerms, ASumOfMonomialsHasTheDefinitionsTermsByEveryWay) {
  // NOLINTNEXTLINE(bugprone-random-generator-seed): a fixed seed is the point, the same cases on every platform
  std::mt19937 random(11232026);
  const std::vector<std::vector<std::uint32_t>> registers{{1},    {3},    {6},    {1, 1},    {2, 3},
                                                          {3, 2}, {0, 4}, {4, 0}, {2, 2, 2}, {1, 3, 2}};
  for (const Integer &modulus : moduli()) {
    for (const std::vector<std::uint32_t> &widths : registers) {
      for (const std::uint32_t terms : {1U, 2U, 5U}) {
        PhasePolynomial polynomial;
        for (std::uint32_t t = 0; t < terms; ++t) {
          PhaseMonomial monomial{.exponents = {},
                                 .coefficient = Integer(static_cast<std::int64_t>(random() % 2001)) - Integer(1000)};
          for (std::size_t c = 0; c < widths.size(); ++c) {
            // small exponents, a few past every register's width, and one far past it
            const std::uint32_t pick = random() % 16;
            monomial.exponents.push_back(pick < 12 ? pick % 5 : pick < 15 ? 5 + (pick % 4) : 61);
          }
          polynomial.monomials.push_back(std::move(monomial));
        }
        expectEveryWayIsTheDefinition(widths, polynomial, modulus);
      }
    }
  }
}

TEST(PhasePolynomialTerms, TheVisitsAreInTheWalksOrder) {
  // (x + 1)(x + 2)(x + 3) mod 1009 on three bits: every set has a term
  const std::vector<Visit> visits =
      visitsOf(construct::forEachPhaseTerm, {3}, productOf({Integer(1), Integer(2), Integer(3)}), Integer(1009),
               math::Context());
  std::vector<std::vector<std::uint32_t>> sets;
  sets.reserve(visits.size());
  for (const Visit &visit : visits) {
    sets.push_back(visit.first);
  }
  EXPECT_EQ(sets, (std::vector<std::vector<std::uint32_t>>{{0}, {0, 1}, {0, 1, 2}, {0, 2}, {1}, {1, 2}, {2}}));
}

TEST(PhasePolynomialTerms, AModulusOfZeroOrOneHasNoTerm) {
  for (const Way way : {&construct::forEachPhaseTerm, &construct::forEachPhaseTermBySetWalk,
                        &construct::forEachPhaseTermFromPointValues}) {
    EXPECT_TRUE(visitsOf(way, {4}, productOf({Integer(1), Integer(2)}), Integer(0), math::Context()).empty());
    EXPECT_TRUE(visitsOf(way, {4}, productOf({Integer(1), Integer(2)}), Integer(1), math::Context()).empty());
  }
}

// On a register wider than the modulus's twos, only the low bits have a term: x^4 and x·x·x·x mod 2^12 on 20 bits,
// against the definition on those 12 bits (a set with a higher bit is 0: x and x mod 2^12 give the same value).
TEST(PhasePolynomialTerms, APowerOfTwoModulusKeepsOnlyItsLowBits) {
  const Integer modulus = math::power2(12);
  const PhasePolynomial power{.monomials = {PhaseMonomial{.exponents = {4}, .coefficient = Integer(1)}}};
  const PhasePolynomial product = productOf({Integer(0), Integer(0), Integer(0), Integer(0)});
  const std::vector<Visit> want = byTheDefinition({12}, power, modulus);
  ASSERT_FALSE(want.empty());
  for (const PhasePolynomial *polynomial : {&power, &product}) {
    EXPECT_EQ(visitsOf(construct::forEachPhaseTermBySetWalk, {20}, *polynomial, modulus, math::Context()), want);
    EXPECT_EQ(visitsOf(construct::forEachPhaseTermFromPointValues, {20}, *polynomial, modulus, math::Context()), want);
    EXPECT_EQ(visitsOf(construct::forEachPhaseTerm, {20}, *polynomial, modulus, math::Context()), want);
  }
}

std::uint64_t workOf(Way way, const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial,
                     const Integer &modulus, std::uint64_t *sets = nullptr) {
  const math::Context ctx;
  const std::uint64_t before = ctx.work_spent();
  std::uint64_t visited = 0;
  EXPECT_TRUE(way(widths, polynomial, modulus, ctx, [&](llvm::ArrayRef<std::uint32_t>, const Integer &) {
    ++visited;
    return true;
  }));
  if (sets != nullptr) {
    *sets = visited;
  }
  return ctx.work_spent() - before;
}

std::vector<Integer> offsetsUpTo(std::uint32_t factors) {
  std::vector<Integer> offsets;
  for (std::uint32_t k = 1; k <= factors; ++k) {
    offsets.emplace_back(k);
  }
  return offsets;
}

// Linear in the factors. (x + 1)…(x + k) on three bits, k doubling from 256 to 4,096: each doubling at
// most 2^1.1 times the work (the walk of the sets, k² a set, would quadruple it).
TEST(PhasePolynomialTerms, AProductsWorkIsLinearInItsFactors) {
  const Integer modulus = math::power2(100) + Integer(1);
  std::vector<std::uint64_t> work;
  for (const std::uint32_t factors : {256U, 512U, 1024U, 2048U, 4096U}) {
    work.push_back(workOf(construct::forEachPhaseTerm, {3}, productOf(offsetsUpTo(factors)), modulus));
  }
  ASSERT_GT(work.front(), 0U);
  for (std::size_t k = 1; k < work.size(); ++k) {
    EXPECT_LE(static_cast<double>(work[k]), 2.15 * static_cast<double>(work[k - 1])) << ::testing::PrintToString(work);
  }
}

// A literal power never costs its value: x^e on three bits for e = 2^8, 2^16, 2^31 − 2 takes work that grows with the
// exponent's bits (the walk of the sets takes e² a set: x^3000 at N = 8 took six seconds).
TEST(PhasePolynomialTerms, APowersWorkGrowsWithItsExponentsBitsOnly) {
  const Integer modulus = math::power2(100) + Integer(1);
  std::vector<std::uint64_t> work;
  for (const std::uint32_t exponent : {1U << 8U, 1U << 16U, (1U << 31U) - 2}) {
    const PhasePolynomial power{.monomials = {PhaseMonomial{.exponents = {exponent}, .coefficient = Integer(1)}}};
    work.push_back(workOf(construct::forEachPhaseTerm, {3}, power, modulus));
    EXPECT_EQ(visitsOf(construct::forEachPhaseTerm, {3}, power, modulus, math::Context()),
              visitsOf(construct::forEachPhaseTermFromPointValues, {3}, power, modulus, math::Context()));
  }
  EXPECT_LE(work[1], (2 * work[0]) + 2) << ::testing::PrintToString(work); // 16 bits against 8
  EXPECT_LE(work[2], (2 * work[1]) + 2) << ::testing::PrintToString(work); // 31 bits against 16
}

// On a register wider than the degree, the work is proportional to the sets: four factors mod 2^100 + 1 on 12, 24 and
// 48 bits (793, 12,950 and 213,052 sets of four bits at most) take no more work a set as the register widens. The
// first factored pricing took every set's subsets again for each set.
TEST(PhasePolynomialTerms, AProductsWorkOnAWideRegisterIsProportionalToItsSets) {
  const Integer modulus = math::power2(100) + Integer(1);
  const PhasePolynomial product = productOf(offsetsUpTo(4));
  std::vector<double> workASet;
  for (const std::uint32_t width : {12U, 24U, 48U}) {
    std::uint64_t sets = 0;
    const std::uint64_t work = workOf(construct::forEachPhaseTerm, {width}, product, modulus, &sets);
    ASSERT_GT(sets, 0U);
    ASSERT_GT(work, 0U);
    workASet.push_back(static_cast<double>(work) / static_cast<double>(sets));
  }
  EXPECT_LE(workASet[1], 1.1 * workASet[0]) << ::testing::PrintToString(workASet);
  EXPECT_LE(workASet[2], 1.1 * workASet[1]) << ::testing::PrintToString(workASet);
}

// The visits of `way` in a Context allowed `steps` steps of work; none where it stops, with whether it refused.
struct FinishedOrNot {
  std::optional<std::vector<Visit>> visits;
  bool refused = false;
};
FinishedOrNot visitsWithin(Way way, const std::vector<std::uint32_t> &widths, const PhasePolynomial &polynomial,
                           const Integer &modulus, std::uint64_t steps) {
  const math::Context ctx(math::Domain(), math::Budget{.compilation_steps = steps});
  std::vector<Visit> visits;
  const bool finished =
      way(widths, polynomial, modulus, ctx, [&](llvm::ArrayRef<std::uint32_t> bits, const Integer &n) {
        visits.emplace_back(std::vector<std::uint32_t>(bits.begin(), bits.end()), n.text());
        return true;
      });
  return {.visits = finished ? std::optional(std::move(visits)) : std::nullopt, .refused = ctx.meter_refused()};
}

// The chosen way never loses what either exact way alone gives: the point values charge all their
// work before any of it, the walk of the sets of a one-limb modulus nothing, so where the point values' charge does not
// fit the work left, the walk is taken. Products and sums of monomials of degree 2 to 16, moduli that are powers of
// two, odd, neither, and of two limbs, on 6 to 12 bits, each under a ladder of step budgets from below the point
// values' charge to past it: wherever one way alone finishes, the chosen way finishes with the same visits and no
// refusal.
TEST(PhasePolynomialTerms, TheChosenWayFinishesWhereverEitherWayAloneDoes) {
  const std::vector<PhasePolynomial> polynomials{
      productOf(offsetsUpTo(2)),
      productOf(offsetsUpTo(12)),
      productOf(offsetsUpTo(16), /*negated=*/true),
      PhasePolynomial{.monomials = {PhaseMonomial{.exponents = {12}, .coefficient = Integer(1)},
                                    PhaseMonomial{.exponents = {1}, .coefficient = Integer(1)}}},
      PhasePolynomial{.monomials = {PhaseMonomial{.exponents = {16}, .coefficient = Integer(5)},
                                    PhaseMonomial{.exponents = {3}, .coefficient = Integer(-2)},
                                    PhaseMonomial{.exponents = {1}, .coefficient = Integer(3)}}},
  };
  const std::vector<Integer> shapes{Integer(64),   Integer(7),       Integer(12),
                                    Integer(1009), math::power2(70), math::power2(70) + Integer(1)};
  std::uint64_t walkTakenWherePointValuesStop = 0; // the ladder reaches below the point values' charge
  for (const PhasePolynomial &polynomial : polynomials) {
    for (const Integer &modulus : shapes) {
      for (const std::uint32_t width : {6U, 9U, 12U}) {
        const std::string what = shown({width}, polynomial, modulus);
        for (std::uint64_t steps = 1; steps <= (std::uint64_t{1} << 20U); steps *= 4) {
          const FinishedOrNot walk =
              visitsWithin(construct::forEachPhaseTermBySetWalk, {width}, polynomial, modulus, steps);
          const FinishedOrNot values =
              visitsWithin(construct::forEachPhaseTermFromPointValues, {width}, polynomial, modulus, steps);
          const FinishedOrNot chosen = visitsWithin(construct::forEachPhaseTerm, {width}, polynomial, modulus, steps);
          if (!walk.visits && !values.visits) {
            continue;
          }
          walkTakenWherePointValuesStop += walk.visits && !values.visits ? 1 : 0;
          ASSERT_TRUE(chosen.visits.has_value()) << what << " within " << steps << " steps";
          EXPECT_FALSE(chosen.refused) << what << " within " << steps << " steps";
          EXPECT_EQ(*chosen.visits, walk.visits ? *walk.visits : *values.visits)
              << what << " within " << steps << " steps";
        }
      }
    }
  }
  EXPECT_GT(walkTakenWherePointValuesStop, 0U);
}

// A phase polynomial's work does not depend on what its Context made and kept before it: the choice
// of way reads the work left, never the memory held, so values and memos made first leave the same steps, both where
// the point values are taken and where the walk is.
TEST(PhasePolynomialTerms, ItsWorkDoesNotDependOnWhatTheContextMadeBefore) {
  const PhasePolynomial highDegree{.monomials = {PhaseMonomial{.exponents = {12}, .coefficient = Integer(1)},
                                                 PhaseMonomial{.exponents = {1}, .coefficient = Integer(1)}}};
  const std::vector<std::pair<std::uint32_t, PhasePolynomial>> cases{
      {3, productOf(offsetsUpTo(40))}, {12, productOf(offsetsUpTo(4))}, {10, highDegree}};
  const auto workIn = [](const math::Context &ctx, std::uint32_t width, const PhasePolynomial &polynomial,
                         const Integer &modulus) {
    ctx.settle_work(); // the work from here counted from a step's start, whatever came before
    const std::uint64_t before = ctx.work_spent();
    EXPECT_TRUE(construct::forEachPhaseTerm({width}, polynomial, modulus, ctx,
                                            [](llvm::ArrayRef<std::uint32_t>, const Integer &) { return true; }));
    return ctx.work_spent() - before;
  };
  for (const Integer &modulus : {Integer(1009), Integer(64), math::power2(70) + Integer(1)}) {
    for (const auto &[width, polynomial] : cases) {
      const std::string what = shown({width}, polynomial, modulus);
      const math::Context fresh;
      math::Context filled(math::Domain(), math::Budget{});
      for (std::int64_t k = 1; k <= 300; ++k) { // values held and memoized first
        ASSERT_TRUE(filled.parse("(n + m + " + std::to_string(k) + ")^6").has_value()) << k;
      }
      ASSERT_GT(filled.nodes_held(), fresh.nodes_held()) << what;
      EXPECT_EQ(workIn(fresh, width, polynomial, modulus), workIn(filled, width, polynomial, modulus)) << what;
    }
  }
}

} // namespace
} // namespace marble::compile::testing
