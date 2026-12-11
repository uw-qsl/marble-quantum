// The words route's run search (Construct/AnchoredRuns.h) looks at each piece a bounded number of times: nesting and
// rising then falling hold for every prefix of a run, so the search stops at the first piece that breaks either. The
// pieces it looks at for 400 factors are at most 3 times those for 200 (a search from scratch at every end was O(m⁴):
// 16 times or more), for factors alternating between two indices that do not nest, between nesting ones, all on both,
// and between two table-shifted digit lists with no cover (a search from every start to its first break was O(m²)).
// The passes are the plain search's, run for run and cover for cover.

#include <algorithm>
#include <random>

#include <gtest/gtest.h>

#include "Construct/AnchoredRuns.h"
#include "marble/math/Sorting.h"

namespace marble::construct {
namespace {

Anchor on(const std::vector<std::size_t> &slots) {
  Anchor a{.base = {}, .digits = {}, .stride = 1};
  for (const std::size_t s : slots) {
    a.digits.push_back(AnchorDigit{.slot = s, .shift = {}});
  }
  return a;
}

std::size_t looks(const std::vector<std::vector<std::size_t>> &pattern, std::size_t m) {
  std::vector<WordPiece> pieces;
  pieces.reserve(m);
  for (std::size_t k = 0; k < m; ++k) {
    pieces.push_back(WordPiece{.anchor = on(pattern[k % pattern.size()]), .gates = {circuit::Mono::X}});
  }
  std::vector<StepPlan> steps;
  std::size_t visited = 0;
  passes(pieces, 0, pieces.size(), steps, &visited);
  return visited;
}

TEST(AnchoredRuns, TheSearchLooksAtEachPieceABoundedNumberOfTimes) {
  for (const std::vector<std::vector<std::size_t>> &pattern : std::vector<std::vector<std::vector<std::size_t>>>{
           {{0}, {1}}, {{0}, {0, 1}}, {{0, 1}}, {{0}, {0, 1}, {0, 1}, {0}}}) {
    const std::size_t small = looks(pattern, 200);
    const std::size_t big = looks(pattern, 400);
    EXPECT_GE(small, 200U);
    EXPECT_LE(big, 3 * small) << pattern.size();
  }
}

// One index read through two tables at a time: pieces alternating between the digits (v₀ + dx[v₁]) and (v₀ + dy[v₁]),
// each reading {v₀, v₁} and none of them with digits {v₀, v₁}: no run reads its registers as they are (no cover), and
// each piece gets a pass of its own digits shifted to them.
std::size_t tabledLooks(std::size_t m) {
  const auto tabled = [](const std::string &name, std::int64_t step) {
    return Anchor{
        .base = {},
        .digits = {AnchorDigit{
            .slot = 0,
            .shift =
                Shift{.kind = ShiftKind::table, .constant = {}, .table = name, .by = 1, .amounts = {step, -step}}}},
        .stride = 1};
  };
  std::vector<WordPiece> pieces;
  pieces.reserve(m);
  for (std::size_t k = 0; k < m; ++k) {
    pieces.push_back(WordPiece{.anchor = k % 2 == 0 ? tabled("dx", 1) : tabled("dy", 2), .gates = {circuit::Mono::X}});
  }
  std::vector<StepPlan> steps;
  std::size_t visited = 0;
  passes(pieces, 0, pieces.size(), steps, &visited);
  EXPECT_EQ(steps.size(), m); // a pass a piece
  return visited;
}

TEST(AnchoredRuns, TheSearchLooksAtEachTabledPieceABoundedNumberOfTimes) {
  EXPECT_LE(tabledLooks(400), 3 * tabledLooks(200));
}

// The rules searched the plain way, from every start to its first break: the reference the linear search must equal.
std::pair<std::size_t, std::size_t> plainRun(const std::vector<WordPiece> &fs, std::size_t from, std::size_t to) {
  std::pair<std::size_t, std::size_t> out{from, from};
  std::vector<IndexSet> runs;
  for (std::size_t end = from; end < to; ++end) {
    const IndexSet r = readSlots(fs[end].anchor);
    for (const IndexSet &b : runs) {
      if (!std::ranges::includes(r, b) && !std::ranges::includes(b, r)) {
        return out;
      }
    }
    bool fell = false;
    for (std::size_t k = from + 1; k < end; ++k) {
      fell = fell || readSlots(fs[k].anchor).size() < readSlots(fs[k - 1].anchor).size();
    }
    if (end > from && r.size() > readSlots(fs[end - 1].anchor).size() && fell) {
      return out;
    }
    runs.push_back(r);
    IndexSet all;
    for (const IndexSet &b : runs) {
      all.insert(b.begin(), b.end());
    }
    for (std::size_t q = from; q <= end; ++q) {
      const std::vector<std::size_t> own = digitSlots(fs[q].anchor);
      if (IndexSet(own.begin(), own.end()) == all) {
        out = {end + 1, q};
        break;
      }
    }
  }
  return out;
}

// Random words over three indices (digits in any order, each unshifted or shifted by a table read at another index):
// the passes the linear search makes are the plain search's, run for run and cover for cover (the pass's slot order).
TEST(AnchoredRuns, TheLinearSearchMakesThePlainSearchsPasses) {
  for (unsigned seed = 0; seed < 3000; ++seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    std::vector<WordPiece> pieces;
    for (int k = pick(1, 12); k > 0; --k) {
      Anchor a{.base = {}, .digits = {}, .stride = 1};
      std::vector<std::size_t> slots{0, 1, 2};
      std::shuffle(slots.begin(), slots.end(), rng);
      slots.resize(static_cast<std::size_t>(pick(0, 3)));
      for (const std::size_t slot : slots) {
        Shift shift;
        if (pick(0, 2) == 0) {
          shift = Shift{.kind = ShiftKind::table,
                        .constant = {},
                        .table = "t",
                        .by = (slot + static_cast<std::size_t>(pick(1, 2))) % 3,
                        .amounts = {1, -1}};
        }
        a.digits.push_back(AnchorDigit{.slot = slot, .shift = shift});
      }
      pieces.push_back(WordPiece{.anchor = a, .gates = {circuit::Mono::X}});
    }
    std::vector<StepPlan> steps;
    passes(pieces, 0, pieces.size(), steps);
    std::size_t at = 0;
    for (const StepPlan &step : steps) {
      const auto &pass = std::get<FusedPlan>(step);
      const auto [end, cover] = plainRun(pieces, at, pieces.size());
      ASSERT_EQ(pass.inPlace, end > at) << "seed " << seed << " at " << at;
      if (end > at) {
        ASSERT_EQ(pass.ops.size(), end - at) << "seed " << seed << " at " << at;
        std::vector<IndexSet> sets;
        for (std::size_t q = at; q < end; ++q) {
          sets.push_back(readSlots(pieces[q].anchor));
        }
        marble::sort(sets, {}, &IndexSet::size);
        std::vector<std::size_t> order; // the cover's digits, those of the smaller index sets first
        for (const IndexSet &set : sets) {
          for (const std::size_t slot : digitSlots(pieces[cover].anchor)) {
            if (set.contains(slot) && !std::ranges::contains(order, slot)) {
              order.push_back(slot);
            }
          }
        }
        ASSERT_EQ(pass.slots, order) << "seed " << seed << " at " << at;
      }
      at += pass.ops.size();
    }
    ASSERT_EQ(at, pieces.size()) << "seed " << seed;
  }
}

} // namespace
} // namespace marble::construct
