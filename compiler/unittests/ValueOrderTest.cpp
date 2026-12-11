// ValueOrder (Select/ValueOrder.h): values kept once each, in their true order where the comparisons that place them
// are decided, apart where one is not, and nothing kept ever lost to a comparison left undecided.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "Select/ValueOrder.h"

namespace marble::select {
namespace {

// A value with an identity (its id, as an expression's) and the number it denotes.
struct Valued {
  int id = 0;
  int number = 0;
  friend bool operator==(const Valued &a, const Valued &b) { return a.id == b.id; }
  static constexpr std::uint64_t kWords = 2; // its id and its number (Support/KeptWords.h)
};

// The numbers' order, except for the ordered pairs of ids it leaves undecided: those in `undecided` always, those in
// `flaky` from their second asking on (a decision answered once, then stopped at its limit: a budget spent between the
// two askings). An order as math answers it, one way round only, and not the same at every asking.
struct PlantedOrder {
  const std::set<std::pair<int, int>> *undecided;
  const std::set<std::pair<int, int>> *flaky;
  std::map<std::pair<int, int>, int> *asks;
  std::optional<bool> operator()(const Valued &a, const Valued &b) const {
    const std::pair<int, int> pair{a.id, b.id};
    if (undecided->contains(pair) || (flaky->contains(pair) && (*asks)[pair]++ > 0)) {
      return std::nullopt;
    }
    return a.number < b.number;
  }
};

struct SameNumber {
  bool operator()(const Valued &a, const Valued &b) const { return a.number == b.number; }
};

using Values = ValueOrder<Valued, PlantedOrder, SameNumber>;

TEST(ValueOrderTest, AValueIsPlacedByComparisonsAskedOnceAndNothingIsAskedAgain) {
  const Valued b{.id = 1, .number = 5};
  const Valued a{.id = 2, .number = 3};
  const Valued bAgain{.id = 3, .number = 5};
  // every comparison of a with b is decided where first asked, and undecided after
  const std::set<std::pair<int, int>> undecided;
  const std::set<std::pair<int, int>> flaky{{a.id, b.id}, {b.id, a.id}};
  std::map<std::pair<int, int>, int> asks;
  Values values(PlantedOrder{.undecided = &undecided, .flaky = &flaky, .asks = &asks}, SameNumber{});
  EXPECT_EQ(values.keep(b).value, b);
  const Values::Kept placed = values.keep(a);
  EXPECT_EQ(placed.value, a);
  EXPECT_EQ(placed.words, Values::kOrderedWords); // its place decided where asked: placed, and nothing asked again
  EXPECT_EQ(values.keep(bAgain).value, b);        // b is still kept, and found
  EXPECT_EQ(values.inOrder(), (std::vector<Valued>{a, b}));
  for (const auto &[pair, count] : asks) {
    EXPECT_EQ(count, 1) << pair.first << " " << pair.second;
  }
}

TEST(ValueOrderTest, AValueKeptIsNotLostWhereItsPlaceIsUndecided) {
  const Valued b{.id = 1, .number = 5};
  const Valued a{.id = 2, .number = 3};
  const Valued bAgain{.id = 3, .number = 5};
  const std::set<std::pair<int, int>> undecided{{a.id, b.id}, {b.id, a.id}};
  const std::set<std::pair<int, int>> flaky;
  std::map<std::pair<int, int>, int> asks;
  Values values(PlantedOrder{.undecided = &undecided, .flaky = &flaky, .asks = &asks}, SameNumber{});
  EXPECT_EQ(values.keep(b).value, b);
  const Values::Kept apart = values.keep(a);
  EXPECT_EQ(apart.value, a);
  EXPECT_EQ(apart.words, Values::kApartWords); // its place was not decided: kept apart
  EXPECT_EQ(values.keep(bAgain).value, b);     // b is still kept, and found
  EXPECT_EQ(values.inOrder(), std::vector<Valued>{b});
  EXPECT_EQ(values.apart(), std::vector<Valued>{a});
}

// The comparisons that place values are the code's own (marble::OrderedTree), the same on every standard library: a
// fixed sequence of values asks a fixed number of them. Selection's interning charges each one (an exact comparison),
// so a count that changed with the library would charge different steps on different platforms.
TEST(ValueOrderTest, AFixedSequenceAsksTheSameComparisonsOnEveryPlatform) {
  const std::set<std::pair<int, int>> none;
  std::map<std::pair<int, int>, int> asks;
  std::size_t asked = 0;
  struct Counted {
    PlantedOrder order;
    std::size_t *asked;
    std::optional<bool> operator()(const Valued &a, const Valued &b) const {
      ++*asked;
      return order(a, b);
    }
  };
  const Counted counted{.order = PlantedOrder{.undecided = &none, .flaky = &none, .asks = &asks}, .asked = &asked};
  ValueOrder<Valued, Counted, SameNumber> values(counted, SameNumber{});
  for (int k = 0; k < 600; ++k) {
    const int number = (k * 263) % 400; // 400 numbers, 200 of them asked again under a new id
    (void)values.keep(Valued{.id = k, .number = number});
  }
  EXPECT_EQ(values.inOrder().size(), 400U);
  EXPECT_EQ(asked, 6594U); // this tree's walks and one comparison more to place each value
}

// Generated: values of a few numbers, each under several ids, kept in a random order (some twice) under orders that
// leave random comparisons undecided, always or from their second asking on. After every keep: every value kept is
// still kept (in the order or apart), the order holds its values in their numbers' strict order, and the value
// answered denotes the number asked; where every comparison is decided, each number is kept once, under the first id
// asked.
TEST(ValueOrderTest, NothingKeptIsLostAndTheOrderStaysTrueUnderUndecidedComparisons) {
  constexpr int kIds = 48;
  constexpr int kNumbers = 10;
  for (const double share : {0.0, 0.05, 0.3}) {
    for (unsigned seed = 0; seed < 100; ++seed) {
      std::mt19937 random(seed);
      std::vector<Valued> ids;
      ids.reserve(kIds);
      for (int id = 0; id < kIds; ++id) {
        ids.push_back({.id = id, .number = std::uniform_int_distribution<int>(0, kNumbers - 1)(random)});
      }
      std::set<std::pair<int, int>> undecided;
      std::set<std::pair<int, int>> flaky;
      std::bernoulli_distribution leftUndecided(share);
      std::bernoulli_distribution always(0.5);
      for (int a = 0; a < kIds; ++a) {
        for (int b = 0; b < kIds; ++b) {
          if (a != b && leftUndecided(random)) {
            (always(random) ? undecided : flaky).insert({a, b});
          }
        }
      }
      std::map<std::pair<int, int>, int> asks;
      std::vector<Valued> asked = ids;
      asked.insert(asked.end(), ids.begin(), ids.begin() + (kIds / 2));
      std::ranges::shuffle(asked, random);
      Values values(PlantedOrder{.undecided = &undecided, .flaky = &flaky, .asks = &asks}, SameNumber{});
      std::set<int> kept;
      std::map<int, int> first; // number -> the id first asked for it
      for (const Valued &v : asked) {
        first.try_emplace(v.number, v.id);
        const Values::Kept answer = values.keep(v);
        ASSERT_EQ(answer.value.number, v.number) << seed;
        if (answer.words != 0) {
          ASSERT_EQ(answer.value, v) << seed;
          kept.insert(v.id);
        } else {
          ASSERT_TRUE(kept.contains(answer.value.id)) << seed;
        }
        const std::vector<Valued> inOrder = values.inOrder();
        std::set<int> held;
        for (const Valued &w : inOrder) {
          held.insert(w.id);
        }
        for (const Valued &w : values.apart()) {
          held.insert(w.id);
        }
        ASSERT_EQ(held, kept) << "a value kept was lost, seed " << seed << ", share " << share;
        for (std::size_t i = 1; i < inOrder.size(); ++i) {
          ASSERT_LT(inOrder[i - 1].number, inOrder[i].number) << seed;
        }
        if (undecided.empty() && flaky.empty()) {
          ASSERT_EQ(answer.value.id, first.at(v.number)) << seed;
        }
      }
      if (undecided.empty() && flaky.empty()) {
        EXPECT_EQ(kept.size(), first.size()) << seed;
        EXPECT_TRUE(values.apart().empty()) << seed;
      }
    }
  }
}

} // namespace
} // namespace marble::select
