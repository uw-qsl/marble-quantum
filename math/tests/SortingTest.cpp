// marble::sort (Sorting.h): sorted, a permutation of its input, stable, for move-only values and projections too;
// marble's heaps: the greatest on top, every pop in order; marble::lower_bound and marble::OrderedTree (Searching.h):
// the first value not before the one sought, values kept in the order their searches found, in place while kept; and
// the comparisons of all of them are their own, the same on every standard library: a fixed input makes a fixed number
// of them (the comparisons are the same on every library, so Context::compare's memo holds the same counts on every
// platform).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/Searching.h"
#include "marble/math/Sorting.h"

namespace marble {
namespace {

struct Keyed {
  int key;
  std::size_t place; // where it was in the input
};

std::vector<Keyed> keyed(std::size_t n, int keys, std::uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_int_distribution<int> draw(0, keys - 1);
  std::vector<Keyed> out;
  out.reserve(n);
  for (std::size_t k = 0; k < n; ++k) {
    out.push_back({.key = draw(random), .place = k});
  }
  return out;
}

TEST(Sorting, SortsStablyAtEverySize) {
  for (std::size_t n = 0; n <= 300; n += n < 40 ? 1 : 37) {
    for (const int keys : {1, 3, 1000}) { // all ties, many ties, few
      std::vector<Keyed> values = keyed(n, keys, static_cast<std::uint32_t>(n * 31 + keys));
      std::vector<std::size_t> count(static_cast<std::size_t>(keys));
      for (const Keyed &v : values) {
        ++count[static_cast<std::size_t>(v.key)];
      }
      marble::sort(values, {}, &Keyed::key);
      for (std::size_t k = 1; k < values.size(); ++k) {
        ASSERT_LE(values[k - 1].key, values[k].key) << n;
        if (values[k - 1].key == values[k].key) {
          ASSERT_LT(values[k - 1].place, values[k].place) << "a tie out of its input's order, n = " << n;
        }
      }
      for (const Keyed &v : values) {
        --count[static_cast<std::size_t>(v.key)];
      }
      EXPECT_EQ(count, std::vector<std::size_t>(static_cast<std::size_t>(keys))) << "not a permutation, n = " << n;
    }
  }
}

TEST(Sorting, TakesAComparatorIteratorsAndMoveOnlyValues) {
  std::vector<int> down = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4};
  marble::sort(down.begin(), down.end(), std::greater<>());
  EXPECT_TRUE(std::ranges::is_sorted(down, std::greater<>()));

  std::deque<std::unique_ptr<int>> owned; // another container's iterators too
  for (int k = 40; k > 0; --k) {
    owned.push_back(std::make_unique<int>(k % 7));
  }
  marble::sort(owned, [](const std::unique_ptr<int> &a, const std::unique_ptr<int> &b) { return *a < *b; });
  for (std::size_t k = 1; k < owned.size(); ++k) {
    ASSERT_LE(*owned[k - 1], *owned[k]);
  }

  std::vector<int> none;
  marble::sort(none);
  EXPECT_TRUE(none.empty());
}

// The comparisons are the algorithm's: a fixed input makes the same number on every platform, so a memoizing
// comparator charges the same. (The numbers are this algorithm's; a change to it changes them, and the steps such a
// comparator charges.)
TEST(Sorting, MakesTheSameComparisonsOnEveryPlatform) {
  const auto comparisons = [](std::vector<int> values) {
    std::size_t made = 0;
    marble::sort(values, [&](int a, int b) {
      ++made;
      return a < b;
    });
    return made;
  };
  std::vector<int> reversed(100);
  for (int k = 0; k < 100; ++k) {
    reversed[static_cast<std::size_t>(k)] = 100 - k;
  }
  std::vector<int> sorted(100);
  for (int k = 0; k < 100; ++k) {
    sorted[static_cast<std::size_t>(k)] = k;
  }
  EXPECT_EQ(comparisons(sorted), 99U); // insertion runs of 16, then one comparison per merge: already in order
  EXPECT_EQ(comparisons(reversed), 735U);
}

TEST(Sorting, AHeapPopsTheGreatestFirst) {
  PriorityQueue<int> queue;
  std::vector<int> pushed;
  for (int k = 0; k < 300; ++k) {
    pushed.push_back((k * 37 + 11) % 51); // values with many ties, in no order
    queue.push(pushed.back());
    if (k % 3 == 2) { // pops between the pushes: the top is the greatest of what is in
      std::vector<int> in = pushed;
      ASSERT_EQ(queue.top(), *std::ranges::max_element(in));
      pushed.erase(std::ranges::find(pushed, queue.top()));
      queue.pop();
    }
  }
  std::vector<int> popped;
  while (!queue.empty()) {
    popped.push_back(queue.top());
    queue.pop();
  }
  EXPECT_TRUE(std::ranges::is_sorted(popped, std::greater<>()));
  EXPECT_EQ(popped.size(), pushed.size());

  std::vector<std::unique_ptr<int>> owned; // the free functions, move-only values, a comparator
  const auto later = [](const std::unique_ptr<int> &a, const std::unique_ptr<int> &b) { return *a > *b; };
  for (int k = 20; k > 0; --k) {
    owned.push_back(std::make_unique<int>(k * 7 % 11));
    marble::push_heap(owned.begin(), owned.end(), later);
  }
  int last = -1;
  for (auto end = owned.end(); end != owned.begin(); --end) {
    marble::pop_heap(owned.begin(), end, later);
    ASSERT_LE(last, **(end - 1)) << "the least first under `later`";
    last = **(end - 1);
  }
}

// A fixed sequence of pushes and pops makes the same comparisons everywhere (the ordinal run's comparator holds and
// charges each pair it compares).
TEST(Sorting, AHeapMakesTheSameComparisonsOnEveryPlatform) {
  std::size_t made = 0;
  const auto less = [&](int a, int b) {
    ++made;
    return a < b;
  };
  PriorityQueue<int, decltype(less)> queue(less);
  for (int k = 0; k < 64; ++k) {
    queue.push((k * 37) % 64);
  }
  while (!queue.empty()) {
    queue.pop();
  }
  EXPECT_EQ(made, 598U); // this sift's: a change to it changes the counts its memoizing comparators hold
}

// marble::lower_bound (Searching.h): the first element not before the value, by the bisection's own comparisons.
TEST(Searching, ALowerBoundIsTheFirstNotBeforeTheValueAtEverySize) {
  for (int n = 0; n <= 70; ++n) {
    std::vector<int> values(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
      values[static_cast<std::size_t>(k)] = 2 * (k / 3); // runs of equal values
    }
    for (int value = -1; value <= (2 * (n / 3)) + 1; ++value) {
      const auto at = marble::lower_bound(values, value);
      EXPECT_EQ(at, std::ranges::lower_bound(values, value)) << n << " " << value;
    }
  }
  struct Term {
    int key;
  };
  const std::vector<Term> terms{{1}, {4}, {9}};
  EXPECT_EQ(marble::lower_bound(terms, 5, std::less<>(), &Term::key) - terms.begin(), 2);
}

TEST(Searching, ALowerBoundMakesTheSameComparisonsOnEveryPlatform) {
  std::vector<int> values(1000);
  std::ranges::iota(values, 0);
  std::size_t made = 0;
  for (int value = 0; value < 1000; value += 7) {
    (void)marble::lower_bound(values, value, [&](int a, int b) {
      ++made;
      return a < b;
    });
  }
  EXPECT_EQ(made, 1427U); // ten comparisons for most of the 143 searches: a change to the bisection changes the counts
}

// A tree of distinct ints, each placed where a search for it ends: its place, none where it was there already.
std::optional<OrderedTree<int>::iterator> place(OrderedTree<int> &tree, int value, std::size_t &asked) {
  const auto at = tree.lower_bound([&](int kept) {
    ++asked;
    return kept < value;
  });
  if (at != tree.end() && *at == value) {
    return std::nullopt;
  }
  return tree.insert(at, value);
}

std::vector<int> contents(const OrderedTree<int> &tree) { return {tree.begin(), tree.end()}; }

TEST(Searching, AnOrderedTreeKeepsItsValuesInTheOrderItsSearchesFound) {
  const std::vector<Keyed> drawn = keyed(4000, 601, 7); // values from 0 to 600, in a fixed random order
  OrderedTree<int> tree;
  std::set<int> reference;
  std::map<int, OrderedTree<int>::iterator> places;
  std::size_t asked = 0;
  for (int step = 0; step < 4000; ++step) {
    const int value = drawn[static_cast<std::size_t>(step)].key;
    if (step % 3 == 2 && !reference.empty()) { // take out a value kept, by its place
      const auto pick = reference.lower_bound(value);
      const int gone = pick == reference.end() ? *reference.begin() : *pick;
      const auto after = tree.erase(places.at(gone));
      reference.erase(gone);
      places.erase(gone);
      const auto next = reference.upper_bound(gone);
      ASSERT_EQ(after == tree.end(), next == reference.end());
      if (next != reference.end()) {
        ASSERT_EQ(*after, *next);
      }
    } else if (const auto at = place(tree, value, asked)) {
      reference.insert(value);
      places.emplace(value, *at);
    }
    ASSERT_EQ(tree.size(), reference.size());
  }
  EXPECT_EQ(contents(tree), std::vector<int>(reference.begin(), reference.end()));
  for (const auto &[value, at] : places) { // every place kept still holds its value
    EXPECT_EQ(*at, value);
  }
  std::vector<int> backwards;
  for (auto at = tree.end(); at != tree.begin();) {
    backwards.push_back(*--at);
  }
  EXPECT_EQ(backwards, std::vector<int>(reference.rbegin(), reference.rend()));
}

TEST(Searching, AnOrderedTreeMakesTheSameComparisonsOnEveryPlatform) {
  OrderedTree<int> tree;
  std::size_t asked = 0;
  for (int k = 0; k < 1000; ++k) {
    (void)place(tree, (k * 377) % 1000, asked); // a fixed order of distinct values
  }
  EXPECT_EQ(tree.size(), 1000U);
  // the walks of this tree's shape (about 10.7 a search): a change to the generator or the rotations changes the counts
  // the comparisons that charge hold
  EXPECT_EQ(asked, 10713U);
}

TEST(Searching, AnOrderedTreeStaysShallowAndIsReleasedWithoutRecursionWhenFilledInOrder) {
  constexpr int kValues = 200000;
  OrderedTree<int> tree;
  std::size_t asked = 0;
  for (int k = 0; k < kValues; ++k) {
    tree.insert(tree.end(), k); // each value the greatest: a search would end at the end
  }
  for (int k = 0; k < kValues; k += 1000) {
    std::size_t walk = 0;
    const auto at = tree.lower_bound([&](int kept) {
      ++walk;
      return kept < k;
    });
    ASSERT_EQ(*at, k);
    asked = std::max(asked, walk);
  }
  // the deepest walk of the fixed generator's shape: a treap's depth is about 1.4 log2(n) on average (25 here)
  EXPECT_LE(asked, 4U * 18U);
}

} // namespace
} // namespace marble
