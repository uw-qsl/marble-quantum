// The frontier filter's index (Select/Skyline.h): on a wide synthetic frontier of thousands of members,
// none dominating another (α rising as T falls), a probe's dominators and dominated are the brute force's, and the
// members and subtrees looked at per probe grow with the logarithm of the set, not with it. Work, not time.

#include <algorithm>
#include <bit>
#include <limits>
#include <memory>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "Select/Frontier.h"
#include "Select/Skyline.h"
#include "marble/math/Context.h"
#include "marble/math/RealBall.h"

namespace marble::select {
namespace {

math::Dyadic at(std::uint64_t v) { return math::Dyadic(static_cast<std::int64_t>(v)); }
CountKey count(std::uint64_t v) { return CountKey::word(v); }
// a + p/q, exactly (q a power of two)
math::Dyadic plus(const math::Dyadic &a, std::int64_t p, std::int64_t q) {
  const math::Dyadic step =
      math::Dyadic::lower_end(math::RealBall::of(*math::Rational::fraction(math::Integer(p), math::Integer(q)), 64));
  return math::Dyadic::sum(a, step, math::Dyadic::kExact, math::Dyadic::Round::down);
}

struct Pool {
  explicit Pool(std::size_t n) {
    for (std::size_t i = 0; i <= n; ++i) {
      realizations.push_back(std::make_shared<Realization>(ExactCount{}));
    }
  }
  math::Context charged; // what an index keeps of the pool's members is charged here, with no budget
  std::vector<std::shared_ptr<Realization>> realizations;
  std::vector<SkylineMember> members;
};

// Adds m to the index, its keeping paid for to `account`'s work in force (Skyline::pay, add).
std::expected<bool, math::Error> put(Skyline &index, const SkylineMember &m, const math::Context &account) {
  auto paid = index.pay(m, account);
  if (!paid) {
    return std::unexpected(paid.error());
  }
  return index.add(m, *std::move(paid));
}

// n members on a front: α rises with i, T falls with i, R and qubits wander
SkylineMember front(const Pool &pool, std::size_t i, std::size_t n) {
  return SkylineMember{.realization = pool.realizations[i].get(),
                       .slot = i,
                       .keyed = true,
                       .lo = at(2 * i), // the order alone matters: α at 2i, its enclosure [2i, 2i + 1]
                       .hi = at((2 * i) + 1),
                       .t = count(2 * (n - i)), // even: a probe between two members takes the odd count between
                       .r = count((i * 7919) % 97),
                       .qubits = count(50 + ((i * 31) % 13)),
                       .efficient = i % 5 != 0,
                       .serial = pool.realizations[i]->serial.value};
}

void randomHistory(bool cliffords);

bool canDominate(const SkylineMember &a, const SkylineMember &b) {
  return (b.efficient ? a.efficient : true) && a.lo <= b.hi && a.t <= b.t && a.r <= b.r && a.qubits <= b.qubits;
}

TEST(Skyline, RefusesBeforeVisitingAnUnaffordableMemberOrSubtree) {
  for (const bool keyedMember : {false, true}) {
    for (const bool keyedProbe : {false, true}) {
      for (const bool above : {false, true}) {
        SCOPED_TRACE((keyedMember ? 4 : 0) + (keyedProbe ? 2 : 0) + (above ? 1 : 0));
        Pool pool(4);
        Skyline index;
        SkylineMember member = front(pool, 0, 4);
        member.keyed = keyedMember;
        for (std::size_t i = 0; i < 4; ++i) {
          member.realization = pool.realizations[i].get();
          member.serial = i;
          ASSERT_TRUE(put(index, member, pool.charged).has_value());
        }
        SkylineMember probe = member;
        probe.keyed = keyedProbe;
        math::Budget budget;
        budget.compilation_steps = 0;
        const math::Context context({}, budget);
        ASSERT_TRUE(context.spend_ops(math::SaturatingCount(math::kStepOps - 2), "preparing the test"));
        SkylineWork work;
        std::uint64_t visited = 0;
        const auto visit = [&](const SkylineMember &) {
          ++visited;
          return false;
        };
        const auto result =
            above ? index.dominators(probe, context, work, visit) : index.dominated(probe, context, work, visit);
        EXPECT_FALSE(result.has_value());
        EXPECT_TRUE(context.meter_refused());
        EXPECT_EQ(work.looked, 1U);
        EXPECT_LE(visited, 1U);
        EXPECT_EQ(index.size(), 4U);
      }
    }
  }
}

TEST(Skyline, RepeatedProbesCanVisitEveryMemberAndPayForEachVisit) {
  for (const bool keyed : {false, true}) {
    const math::Context context;
    // Identical first-target coordinates can still be incomparable at the other targets. The index must offer each
    // member for comparison. A probe without a key also needs every member.
    for (const std::size_t size : {64, 128, 256, 512}) {
      Pool pool(size);
      Skyline index;
      SkylineMember point = front(pool, 0, size);
      point.keyed = keyed;
      for (std::size_t i = 0; i < size; ++i) {
        point.realization = pool.realizations[i].get();
        point.serial = i;
        ASSERT_TRUE(put(index, point, pool.charged).has_value());
      }
      SkylineWork work;
      context.settle_work();
      const auto before = context.work_spent();
      for (std::size_t i = 0; i < size; ++i) {
        const auto searched = index.dominators(point, context, work, [](const SkylineMember &) { return false; });
        ASSERT_TRUE(searched.has_value());
        EXPECT_FALSE(*searched);
      }
      EXPECT_EQ(work.looked, size * size);
      EXPECT_EQ(context.work_spent() - before, work.looked / math::kStepOps);
    }
  }
}

TEST(Skyline, AWideFrontierIsSearchedInLogarithmicWork) {
  const math::Context context;
  for (const std::size_t n : {500U, 4000U}) {
    Pool pool(n);
    Skyline index;
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_TRUE(put(index, front(pool, i, n), pool.charged).has_value());
    }
    std::uint64_t looked = 0;
    for (std::size_t probe = 3; probe < n; probe += n / 97) {
      SkylineMember p = front(pool, probe, n);
      p.realization = pool.realizations[n].get(); // a new member between its neighbours, a little cheaper in T
      p.lo = plus(p.lo, 1, 2);                    // a quarter of the way to the next member (its α is at 2i + 2)
      p.hi = plus(p.hi, 1, 2);
      p.t = count((2 * (n - probe)) - 1);
      p.efficient = true;
      SkylineWork work;
      std::set<const Realization *> above;
      std::set<const Realization *> below;
      ASSERT_TRUE(index
                      .dominators(p, context, work,
                                  [&](const SkylineMember &m) {
                                    if (canDominate(m, p)) {
                                      above.insert(m.realization);
                                    }
                                    return false;
                                  })
                      .has_value());
      ASSERT_TRUE(index
                      .dominated(p, context, work,
                                 [&](const SkylineMember &m) {
                                   if (canDominate(p, m)) {
                                     below.insert(m.realization);
                                   }
                                   return false;
                                 })
                      .has_value());
      std::set<const Realization *> wantAbove;
      std::set<const Realization *> wantBelow;
      for (std::size_t i = 0; i < n; ++i) {
        const SkylineMember m = front(pool, i, n);
        if (canDominate(m, p)) {
          wantAbove.insert(m.realization);
        }
        if (canDominate(p, m)) {
          wantBelow.insert(m.realization);
        }
      }
      EXPECT_EQ(below, wantBelow) << "n = " << n << ", probe " << probe;
      EXPECT_EQ(above, wantAbove) << "n = " << n << ", probe " << probe;
      looked += work.looked;
    }
    // about 100 probes: a few times the logarithm of n each, where all pairs is n each
    EXPECT_LT(looked, 100U * 16U * std::bit_width(n)) << "n = " << n << ": " << looked << " looked at";
  }
}

// A double's exact value, and a cell as one integer (the exponent followed by the leading bits, where bits ≥ 0), as
// the grid's cells have always been numbered.
math::Dyadic exactly(double v) {
  const auto rational = math::Rational::of_double(v);
  EXPECT_TRUE(rational.has_value());
  return math::Dyadic::lower_end(math::RealBall::of(rational.value_or(math::Rational(0)), 64));
}
std::int64_t numbered(double v, int bits) {
  const GridCell cell = gridCell(exactly(v), bits);
  if (bits < 0 || cell.first == std::numeric_limits<std::int64_t>::min() ||
      cell.first == std::numeric_limits<std::int64_t>::max()) {
    return cell.first;
  }
  return (cell.first * static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(bits))) +
         static_cast<std::int64_t>(cell.second);
}

// The thinning grid's cell is integer arithmetic on the value's exact exponent and significand: monotone, one cell a
// binade at 0 bits, the top significand bits after it, the exponent's coarsening below, and the cells of 0 and +∞ apart
TEST(Skyline, TheGridCellIsExactAndMonotone) {
  EXPECT_EQ(numbered(1.0, 0), 1);
  EXPECT_EQ(numbered(1.5, 0), 1);
  EXPECT_EQ(numbered(2.0, 0), 2);
  // v = m·2^e, m in [1/2, 1): the cell is e followed by the top bits of m, its leading one among them
  EXPECT_EQ(numbered(1.0, 2), 6);
  EXPECT_EQ(numbered(1.25, 2), 6);
  EXPECT_EQ(numbered(1.5, 2), 7);
  EXPECT_EQ(numbered(1.75, 2), 7);
  EXPECT_EQ(numbered(1024.0, -3), static_cast<std::int64_t>(11U >> 3U));
  EXPECT_EQ(numbered(0.0, 3), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(gridCell(math::Dyadic::infinity(), 3).first, std::numeric_limits<std::int64_t>::max());
  double last = 1e-300;
  GridCell before = gridCell(exactly(last), 5);
  for (int i = 0; i < 2000; ++i) {
    last *= 1.37;
    const GridCell cell = gridCell(exactly(last), 5);
    EXPECT_GE(cell, before);
    before = cell;
  }
}

// The cell is read from the exact value, at every magnitude: 2^100 − 1 sits in its own binade, below 2^100's (a double
// rounds it to 2^100), and values past the doubles' range (2^5000, 2^−5000) have cells of their own exponents.
TEST(Skyline, TheGridCellReadsTheExactValue) {
  const math::Dyadic below = math::Dyadic::of(math::power2(100) - math::Integer(1));
  const math::Dyadic power = math::Dyadic::of(math::power2(100));
  for (const int bits : {0, 1, 5, 52}) {
    EXPECT_LT(gridCell(below, bits), gridCell(power, bits)) << bits;
  }
  EXPECT_EQ(gridCell(below, 10), GridCell(100, (std::uint64_t{1} << 10U) - 1));
  const math::Dyadic huge = math::Dyadic::of(math::power2(5000));
  const math::Dyadic tiny =
      math::Dyadic::lower_end(math::RealBall::of(*math::Rational::fraction(math::Integer(1), math::power2(5000)), 64));
  EXPECT_EQ(gridCell(huge, 4).first, 5001);
  EXPECT_EQ(gridCell(tiny, 4).first, -4999);
  EXPECT_LT(gridCell(tiny, 4), gridCell(exactly(std::numeric_limits<double>::denorm_min()), 4));
  EXPECT_LT(gridCell(exactly(std::numeric_limits<double>::max()), 4), gridCell(huge, 4));
}

// The index against brute force through inserts, removals (the last member taking the place) and probes: members with
// equal lower ends, both efficient marks, and members with no place; a probe with and without a place; with the
// Cliffords a coordinate (a cost model that counts them) and without (0 for every member: they prune nothing)
TEST(Skyline, ARandomHistoryAgreesWithBruteForce) {
  for (const bool cliffords : {false, true}) {
    randomHistory(cliffords);
  }
}

void randomHistory(bool cliffords) {
  const math::Context context;
  std::uint64_t state = 12345;
  const auto next = [&](std::uint64_t below) {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    return (state >> 33U) % below;
  };
  constexpr std::size_t kPool = 400;
  Pool pool(kPool);
  Skyline index;
  std::vector<SkylineMember> set; // the set's vector, by slot
  std::size_t used = 0;
  const auto random = [&](const Realization *r) {
    SkylineMember m;
    m.realization = r;
    m.serial = r->serial.value;
    m.keyed = next(7) != 0;            // one in seven has no place
    const std::uint64_t lo = next(12); // equal lower ends are common
    m.lo = at(lo);
    m.hi = at(lo + next(3));
    m.t = count(next(10));
    m.r = count(next(10));
    m.qubits = count(next(10));
    m.cliffords = cliffords ? count(next(10)) : count(0);
    m.efficient = next(2) == 0;
    return m;
  };
  const auto fitsAbove = [](const SkylineMember &m, const SkylineMember &p) {
    return !m.keyed || (m.keyed && (p.efficient ? m.efficient : true) && m.lo <= p.hi && m.t <= p.t && m.r <= p.r &&
                        m.qubits <= p.qubits && m.cliffords <= p.cliffords);
  };
  const auto fitsBelow = [](const SkylineMember &m, const SkylineMember &p) {
    return !m.keyed || (m.keyed && (p.efficient ? true : !m.efficient) && m.hi >= p.lo && m.t >= p.t && m.r >= p.r &&
                        m.qubits >= p.qubits && m.cliffords >= p.cliffords);
  };
  for (int step = 0; step < 3000; ++step) {
    if (used < kPool && (set.empty() || next(3) != 0)) {
      SkylineMember m = random(pool.realizations[used++].get());
      m.slot = set.size();
      ASSERT_TRUE(put(index, m, pool.charged).has_value());
      set.push_back(m);
    } else if (!set.empty()) {
      const std::size_t slot = next(set.size());
      ASSERT_TRUE(index.removeSlot(slot).has_value());
      set[slot] = set.back();
      set[slot].slot = slot;
      set.pop_back();
    }
    ASSERT_EQ(index.size(), set.size());
    for (const SkylineMember &m : set) {
      ASSERT_NE(index.member(m.realization), nullptr);
      ASSERT_EQ(index.member(m.realization)->slot, m.slot) << "step " << step;
    }
    SkylineMember const p = random(pool.realizations[kPool].get());
    SkylineWork work;
    std::set<const Realization *> above;
    std::set<const Realization *> below;
    ASSERT_TRUE(index
                    .dominators(p, context, work,
                                [&](const SkylineMember &m) {
                                  above.insert(m.realization);
                                  return false;
                                })
                    .has_value());
    ASSERT_TRUE(index
                    .dominated(p, context, work,
                               [&](const SkylineMember &m) {
                                 below.insert(m.realization);
                                 return false;
                               })
                    .has_value());
    std::set<const Realization *> wantAbove;
    std::set<const Realization *> wantBelow;
    for (const SkylineMember &m : set) {
      if (!p.keyed || fitsAbove(m, p)) {
        wantAbove.insert(m.realization);
      }
      if (!p.keyed || fitsBelow(m, p)) {
        wantBelow.insert(m.realization);
      }
    }
    ASSERT_EQ(above, wantAbove) << "step " << step << (cliffords ? ", with Cliffords" : "");
    ASSERT_EQ(below, wantBelow) << "step " << step << (cliffords ? ", with Cliffords" : "");
  }
}

// Members with equal lower ends are visited in creation order, whatever their addresses: the serials run against the
// pool's order here (address order would visit the other way)
TEST(Skyline, EqualLowerEndsAreVisitedByCreationNumber) {
  const math::Context context;
  constexpr std::size_t kCount = 8;
  Pool const pool(kCount + 1);
  Skyline index;
  for (std::size_t i = 0; i < kCount; ++i) {
    SkylineMember m = front(pool, i, kCount);
    m.keyed = true;
    m.lo = at(5);
    m.hi = at(6);
    m.t = m.r = m.qubits = count(1);
    m.efficient = true;
    m.serial = 100 - i;                            // the later in the pool, the earlier created
    EXPECT_EQ(put(index, m, pool.charged), i > 0); // the first has the lower end to itself, the others tie
  }
  SkylineMember p = front(pool, kCount, kCount);
  p.keyed = true;
  p.lo = at(5);
  p.hi = at(6);
  p.t = p.r = p.qubits = count(2);
  p.efficient = true;
  SkylineWork work;
  std::vector<std::uint64_t> seen;
  ASSERT_TRUE(index
                  .dominators(p, context, work,
                              [&](const SkylineMember &m) {
                                seen.push_back(m.serial);
                                return false;
                              })
                  .has_value());
  EXPECT_EQ(seen.size(), kCount);
  EXPECT_TRUE(std::ranges::is_sorted(seen)) << "visited in creation order";
}

// A realization added to an index twice is an internal error in every build (Selector::keep skips a candidate it
// already holds, so this is a bug, never an input)
TEST(Skyline, ARejectedInsertionPreservesTheIndex) {
  Pool const pool(2);
  Skyline index;
  ASSERT_TRUE(put(index, front(pool, 0, 2), pool.charged).has_value());
  const std::expected<bool, math::Error> duplicate = put(index, front(pool, 0, 2), pool.charged);
  ASSERT_FALSE(duplicate.has_value());
  EXPECT_EQ(duplicate.error().code, math::ErrorCode::internal);
  EXPECT_NE(duplicate.error().message.find("already occupies slot 0"), std::string::npos);
  EXPECT_EQ(index.size(), 1U);
  ASSERT_TRUE(put(index, front(pool, 1, 2), pool.charged).has_value());
  EXPECT_EQ(index.size(), 2U);
  const auto missing = index.removeSlot(2);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().code, math::ErrorCode::internal);
  EXPECT_NE(missing.error().message.find("Cannot remove slot 2 from a frontier with 2 slots"), std::string::npos);
  EXPECT_EQ(index.size(), 2U);
}

// The grid cell on the corner cases
TEST(Skyline, TheGridCellOnTheCorners) {
  EXPECT_EQ(numbered(-1.0, 4), std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(numbered(-0.0, 4), std::numeric_limits<std::int64_t>::min());
  // a subnormal is a cell of its own exponent, and below the least normal
  const double tiny = std::numeric_limits<double>::denorm_min();
  EXPECT_LT(numbered(tiny, 4), numbered(std::numeric_limits<double>::min(), 4));
  EXPECT_LE(gridCell(exactly(tiny), 4), gridCell(exactly(2 * tiny), 4));
  // more bits than the cell reads are clamped to its 52 below the leading one
  EXPECT_EQ(gridCell(exactly(1.5), 53), gridCell(exactly(1.5), 52));
  EXPECT_EQ(gridCell(exactly(1.5), 1000), gridCell(exactly(1.5), 52));
  // the doubles' exponents are one cell at −kExponentBits − 1
  EXPECT_EQ(numbered(std::numeric_limits<double>::max(), -kExponentBits - 1), 0);
  EXPECT_EQ(numbered(std::numeric_limits<double>::min(), -kExponentBits - 1), -1);
}

// Keeping a frontier's member is refused by no budget (storage is charged to no meter: the memory net is its
// ceiling): paid for under a budget of one step, the member is kept and its realizations, the parts below it among
// them, are marked as kept.
TEST(Skyline, KeepingAMemberIsRefusedByNoBudget) {
  Pool pool(2);
  const auto below = std::make_shared<Realization>(ExactCount{});
  pool.realizations[0]->parts.push_back(below);
  Skyline index;
  const SkylineMember m = front(pool, 0, 2);
  const math::Context poor(math::Domain(), math::Budget{.compilation_steps = 1});
  ASSERT_TRUE(put(index, m, poor).has_value());
  EXPECT_FALSE(poor.meter_refused());
  EXPECT_EQ(index.size(), 1U);
  EXPECT_TRUE(pool.realizations[0]->storageCharged);
  EXPECT_TRUE(below->storageCharged);
}

// add takes only the payment for the member it adds: a member added with another's payment is an internal error, and
// the index stays as it was.
TEST(Skyline, AMemberIsAddedOnlyWithItsOwnPayment) {
  const Pool pool(2);
  Skyline index;
  const math::Context ample;
  std::expected<Skyline::Paid, math::Error> paid = index.pay(front(pool, 0, 2), ample);
  ASSERT_TRUE(paid.has_value());
  const std::expected<bool, math::Error> other = index.add(front(pool, 1, 2), *std::move(paid));
  ASSERT_FALSE(other.has_value());
  EXPECT_EQ(other.error().code, math::ErrorCode::internal);
  EXPECT_EQ(index.size(), 0U);
}

// A count's key orders counts as their places do (countPlace): a word below 2^64 as that integer, a place at or past
// 2^64 above every word and among such places by its exact value, +∞ the last; a key equals its copy.
TEST(Skyline, ACountKeyOrdersAsTheCountsDo) {
  constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
  const math::Dyadic half(static_cast<std::int64_t>(std::uint64_t{1} << 32U));
  const math::Dyadic word = math::Dyadic::product(half, half, math::Dyadic::kExact, math::Dyadic::Round::down);
  const math::Dyadic past = math::Dyadic::sum(word, at(1), math::Dyadic::kExact, math::Dyadic::Round::down);
  const std::vector<CountKey> ascending{CountKey::word(0),
                                        CountKey::word(1),
                                        CountKey::word(kMost - 1),
                                        CountKey::word(kMost),
                                        CountKey::wide(word),
                                        CountKey::wide(past),
                                        CountKey::wide(math::Dyadic::infinity())};
  const std::vector<CountKey> copies(ascending.begin(), ascending.end());
  for (std::size_t i = 0; i < ascending.size(); ++i) {
    EXPECT_EQ(copies[i], ascending[i]);
    for (std::size_t j = i + 1; j < ascending.size(); ++j) {
      EXPECT_LT(ascending[i], ascending[j]) << i << " " << j;
      EXPECT_GT(ascending[j], ascending[i]) << i << " " << j;
      EXPECT_NE(ascending[i], ascending[j]) << i << " " << j;
    }
  }
  EXPECT_EQ(CountKey::wide(past), CountKey::wide(past));
}

// Whether a set's members can be moved out as a plain vector.
template <class Set>
concept ReleasedAsAVector = requires(Set set) { std::move(set).release(); };

// A join's working set holds its members while the join runs, marking nothing kept; the members it hands on are
// marked kept when they are paid for, the part below them with them, and nothing else is.
TEST(Skyline, AJoinsWorkingSetHoldsAndWhatItHandsOnIsMarkedKept) {
  constexpr std::size_t kMembers = 16;
  const Pool pool(kMembers);
  const auto below = std::make_shared<Realization>(ExactCount{});
  for (const auto &member : pool.realizations) {
    member->parts.push_back(below);
  }
  Skyline index;
  for (std::size_t i = 0; i < kMembers; ++i) {
    const SkylineMember m = front(pool, i, kMembers);
    ASSERT_TRUE(index.add(m, index.hold(m)).has_value());
  }
  EXPECT_EQ(index.size(), kMembers);
  EXPECT_FALSE(below->storageCharged);
  EXPECT_FALSE(pool.realizations[0]->storageCharged);
  const math::Context handed;
  ASSERT_TRUE(payForKeeping(*pool.realizations[0], 1, handed).has_value());
  ASSERT_TRUE(payForKeeping(*pool.realizations[1], 1, handed).has_value());
  EXPECT_TRUE(pool.realizations[0]->storageCharged);
  EXPECT_TRUE(below->storageCharged);
  EXPECT_FALSE(pool.realizations[2]->storageCharged);
  static_assert(!ReleasedAsAVector<JoinSet>);
  static_assert(ReleasedAsAVector<Frontier>);
}

} // namespace
} // namespace marble::select
