// The uncontrol pass's maps from literals to epochs (lib/Circuit/PassLiteralEpochs.h), against std::map: random maps
// that share entries, literals from 0 to 2^64 - 1 and epochs from 0 to 2^64 - 1; equal maps are one handle whatever
// the order they were built in; the union and the intersection of two maps cost what the maps differ in, not their
// size; and stale entries are read once.

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "PassLiteralEpochs.h"

namespace marble::circuit::passes {
namespace {

using Oracle = std::map<std::uint64_t, std::uint64_t>;

struct Built {
  LiteralEpochMap map;
  Oracle oracle;
};

Oracle unitedOracle(const Oracle &a, const Oracle &b) {
  Oracle out = a;
  for (const auto &[literal, epoch] : b) {
    const auto [at, inserted] = out.try_emplace(literal, epoch);
    if (!inserted && at->second < epoch) {
      at->second = epoch;
    }
  }
  return out;
}

Oracle agreedOracle(const Oracle &a, const Oracle &b) {
  Oracle out;
  for (const auto &[literal, epoch] : a) {
    if (const auto found = b.find(literal); found != b.end() && found->second == epoch) {
      out.emplace(literal, epoch);
    }
  }
  return out;
}

// Every literal of the oracle at its epoch, and literals beside them absent.
void expectHolds(const LiteralEpochMap &map, const Oracle &oracle) {
  EXPECT_EQ(map.empty(), oracle.empty());
  for (const auto &[literal, epoch] : oracle) {
    EXPECT_EQ(map.epochOf(literal), std::optional(epoch)) << literal;
    for (const std::uint64_t beside : {literal - 1, literal + 1, literal ^ (std::uint64_t{1} << 63U)}) {
      EXPECT_EQ(map.epochOf(beside).has_value(), oracle.contains(beside)) << beside;
    }
  }
}

class RandomEntries {
public:
  explicit RandomEntries(std::uint64_t seed) : random_(seed) {}
  // Mostly dense small literals, as the pass numbers them, with the extremes of 64 bits among them.
  std::uint64_t literal() {
    constexpr std::uint64_t top = ~std::uint64_t{0};
    constexpr std::uint64_t half = std::uint64_t{1} << 63U;
    constexpr std::array<std::uint64_t, 6> extremes = {0, 1, top, top - 1, half, half - 1};
    switch (random_() % 8) {
    case 0:
      return random_();
    case 1:
      return extremes[random_() % extremes.size()];
    default:
      return random_() % 64;
    }
  }
  std::uint64_t epoch() { return random_() % 5 == 0 ? ~std::uint64_t{0} - (random_() % 3) : random_() % 4; }
  std::size_t below(std::size_t n) { return random_() % n; }

private:
  std::mt19937_64 random_;
};

TEST(PassLiteralEpochs, RandomSharedMapsAgreeWithTheOracle) {
  std::uint64_t steps = 0;
  LiteralEpochMaps maps(steps);
  RandomEntries draw(20261202);
  std::vector<Built> built{Built{}};
  for (int round = 0; round < 400; ++round) {
    Built next = built[draw.below(built.size())]; // a map extends one made before, sharing its entries
    for (std::size_t added = draw.below(6); added > 0; --added) {
      const std::uint64_t literal = draw.literal();
      const std::uint64_t epoch = draw.epoch();
      next.map = maps.withEntry(next.map, literal, epoch);
      next.oracle = unitedOracle(next.oracle, Oracle{{literal, epoch}});
    }
    expectHolds(next.map, next.oracle);
    built.push_back(std::move(next));
  }
  for (int pair = 0; pair < 400; ++pair) {
    const Built &a = built[draw.below(built.size())];
    const Built &b = built[draw.below(built.size())];
    const LiteralEpochMap united = maps.united(a.map, b.map);
    const LiteralEpochMap agreed = maps.agreed(a.map, b.map);
    expectHolds(united, unitedOracle(a.oracle, b.oracle));
    expectHolds(agreed, agreedOracle(a.oracle, b.oracle));
    EXPECT_EQ(united, maps.united(b.map, a.map));
    EXPECT_EQ(agreed, maps.agreed(b.map, a.map));
    EXPECT_EQ(maps.united(united, a.map), united);
    EXPECT_EQ(maps.agreed(agreed, a.map), agreed);
  }
}

TEST(PassLiteralEpochs, EqualMapsAreOneHandleWhateverTheirOrder) {
  std::uint64_t steps = 0;
  LiteralEpochMaps maps(steps);
  RandomEntries draw(7);
  for (int round = 0; round < 50; ++round) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> entries;
    for (std::size_t added = 1 + draw.below(40); added > 0; --added) {
      entries.emplace_back(draw.literal(), draw.epoch());
    }
    LiteralEpochMap forward;
    LiteralEpochMap backward;
    std::array<LiteralEpochMap, 2> halves;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      forward = maps.withEntry(forward, entries[i].first, entries[i].second);
      const auto &[literal, epoch] = entries[entries.size() - 1 - i];
      backward = maps.withEntry(backward, literal, epoch);
      halves[i % 2] = maps.withEntry(halves[i % 2], entries[i].first, entries[i].second);
    }
    EXPECT_EQ(forward, backward);
    EXPECT_EQ(maps.united(halves[0], halves[1]), forward);
    EXPECT_EQ(maps.united(forward, LiteralEpochMap{}), forward);
    EXPECT_EQ(maps.agreed(forward, forward), forward);
    EXPECT_TRUE(maps.agreed(forward, LiteralEpochMap{}).empty());
    // a later epoch replaces an earlier one, an earlier one changes nothing
    const std::uint64_t literal = entries.front().first;
    const std::optional<std::uint64_t> recorded = forward.epochOf(literal);
    ASSERT_TRUE(recorded.has_value());
    const std::uint64_t epoch = recorded.value_or(0);
    if (epoch > 0) {
      EXPECT_EQ(maps.withEntry(forward, literal, epoch - 1), forward);
    }
    if (epoch < ~std::uint64_t{0}) {
      const LiteralEpochMap later = maps.withEntry(forward, literal, epoch + 1);
      EXPECT_EQ(later.epochOf(literal), std::optional(epoch + 1));
      EXPECT_EQ(maps.agreed(later, forward), maps.agreed(forward, later));
      EXPECT_FALSE(maps.agreed(later, forward).epochOf(literal).has_value());
    }
  }
}

// Two maps share n entries and differ in four. Their union and intersection open the subtrees on the paths to the
// four, so their steps grow with the depth of the trie (log n), not with n.
TEST(PassLiteralEpochs, UnionAndIntersectionCostWhatTheMapsDifferIn) {
  std::vector<std::pair<double, std::uint64_t>> unions;
  std::vector<std::pair<double, std::uint64_t>> intersections;
  for (const std::uint64_t n : {64U, 256U, 1024U, 4096U, 16384U}) {
    std::uint64_t steps = 0;
    LiteralEpochMaps maps(steps);
    LiteralEpochMap shared;
    for (std::uint64_t literal = 0; literal < n; ++literal) {
      shared = maps.withEntry(shared, (literal * 7) % n, literal % 3);
    }
    const LiteralEpochMap a = maps.withEntry(maps.withEntry(shared, n, 0), n + 2, 0);
    const LiteralEpochMap b = maps.withEntry(maps.withEntry(shared, n + 1, 0), 0, 9);
    std::uint64_t before = steps;
    const LiteralEpochMap united = maps.united(a, b);
    unions.emplace_back(static_cast<double>(n), steps - before);
    before = steps;
    const LiteralEpochMap agreed = maps.agreed(a, b);
    intersections.emplace_back(static_cast<double>(n), steps - before);
    EXPECT_EQ(united.epochOf(0), std::optional<std::uint64_t>(9));
    EXPECT_FALSE(agreed.epochOf(0).has_value());
    EXPECT_FALSE(agreed.epochOf(n).has_value());
    EXPECT_EQ(agreed.epochOf(1), shared.epochOf(1));
  }
  for (const auto *ladder : {&unions, &intersections}) {
    const auto &middle = (*ladder)[ladder->size() / 2];
    const auto &last = ladder->back();
    const double exponent = std::log(static_cast<double>(last.second) / static_cast<double>(middle.second)) /
                            std::log(last.first / middle.first);
    EXPECT_LE(exponent, 0.25) << middle.second << " steps at n = " << middle.first << ", " << last.second
                              << " at n = " << last.first;
  }
}

// n maps each extend one map of n entries by one entry; every entry then goes stale. Asking each map whether an entry
// is current reads the shared entries once, not n times; a current entry is still found.
TEST(PassLiteralEpochs, StaleEntriesAreReadOnce) {
  std::vector<std::pair<double, std::uint64_t>> ladder;
  for (const std::uint64_t n : {64U, 256U, 1024U, 4096U}) {
    std::uint64_t steps = 0;
    LiteralEpochMaps maps(steps);
    LiteralEpochMap shared;
    for (std::uint64_t literal = 0; literal < n; ++literal) {
      shared = maps.withEntry(shared, literal, 1);
    }
    std::vector<LiteralEpochMap> extended;
    extended.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
      extended.push_back(maps.withEntry(shared, n + i, 1));
    }
    std::uint64_t staleBelow = n; // literals below it hold no more; the test only grows it, as epochs pass
    const auto current = [&](std::uint64_t literal, std::uint64_t epoch) {
      return epoch == 1 && literal >= staleBelow;
    };
    const std::uint64_t before = steps;
    EXPECT_FALSE(maps.anyCurrent(shared, current));
    for (std::uint64_t i = 0; i < n; ++i) {
      EXPECT_TRUE(maps.anyCurrent(extended[i], current)) << i;
      staleBelow = n + i + 1;
      EXPECT_FALSE(maps.anyCurrent(extended[i], current)) << i;
    }
    ladder.emplace_back(static_cast<double>(n), steps - before);
  }
  const auto &middle = ladder[ladder.size() / 2];
  const auto &last = ladder.back();
  const double exponent = std::log(static_cast<double>(last.second) / static_cast<double>(middle.second)) /
                          std::log(last.first / middle.first);
  EXPECT_LE(exponent, 1.25) << middle.second << " steps at n = " << middle.first << ", " << last.second
                            << " at n = " << last.first;
}

// A map of n entries holds n leaves and n - 1 branches; what other maps made and dropped is freed, and nothing is
// left once no map is held.
TEST(PassLiteralEpochs, NodesAreFreedOnceNoMapHoldsThem) {
  std::uint64_t steps = 0;
  LiteralEpochMaps maps(steps);
  {
    LiteralEpochMap kept;
    for (std::uint64_t literal = 0; literal < 256; ++literal) {
      kept = maps.withEntry(kept, literal * 3, 1);
    }
    const std::uint64_t held = maps.nodesAlive();
    EXPECT_EQ(held, (2 * 256) - 1);
    for (std::uint64_t round = 0; round < 100; ++round) {
      const LiteralEpochMap extended = maps.withEntry(kept, 1000 + round, 2);
      const LiteralEpochMap other = maps.withEntry(kept, 2000 + round, 3);
      EXPECT_EQ(maps.agreed(extended, other), kept);
      EXPECT_EQ(maps.united(extended, other).epochOf(2000 + round), std::optional<std::uint64_t>(3));
      LiteralEpochMap copied = extended;
      copied = other; // a handle let go of and taken again
      const LiteralEpochMap &same = copied;
      copied = same;
      EXPECT_EQ(copied, other);
    }
    EXPECT_EQ(maps.nodesAlive(), held);
  }
  EXPECT_EQ(maps.nodesAlive(), 0U);
}

} // namespace
} // namespace marble::circuit::passes
