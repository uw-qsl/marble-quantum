// The slot permutations of a sum of blocks' products: the transpositions, and the layouts of a ⊗ of
// factors against the canonical one, applied to labelled slots.

#include <gtest/gtest.h>

#include "Select/SumReading.h"

namespace marble::select {
namespace {

using Slots = std::vector<int>;

Slots permuted(Slots slots, const Transpositions &swaps) {
  for (const auto &[a, b] : swaps) {
    std::swap(slots[a], slots[b]);
  }
  return slots;
}

TEST(SharedLayoutTest, TranspositionsMoveEachSlotToItsTarget) {
  const std::vector<unsigned> target{2, 0, 1, 3};
  const Slots slots{0, 1, 2, 3};
  const Slots moved = permuted(slots, transpositions(target));
  for (unsigned s = 0; s < 4; ++s) {
    EXPECT_EQ(moved[target[s]], static_cast<int>(s));
  }
  EXPECT_EQ(transpositions(target).size(), 2U); // a 3-cycle: 3 − 1
  EXPECT_TRUE(transpositions(std::vector<unsigned>{0, 1, 2}).empty());
}

// P placed in each of three square slots: the piece goes to the lowest slot and back; the swaps of the identity are
// none.
TEST(SharedLayoutTest, SquareFactors) {
  const SlotCounts i{.rows = 1, .cols = 1};
  for (std::size_t piece = 0; piece < 3; ++piece) {
    const std::vector<SlotCounts> factors{i, i, i};
    const std::optional<SlotLayout> layout = slotLayout(factors, piece);
    ASSERT_TRUE(layout.has_value());
    // the content of actual column slot s (labelled s) lands where the piece's slot is lowest
    const Slots columns = permuted({0, 1, 2}, layout->columns);
    EXPECT_EQ(columns[0], static_cast<int>(2 - piece));
    EXPECT_EQ(layout->columns.size(), piece == 0 ? 2U : piece == 1 ? 1U : 0U); // the residual keeps its order
    EXPECT_EQ(layout->rows.size(), layout->columns.size());
  }
  const std::optional<SlotLayout> whole = slotLayout(std::vector<SlotCounts>{i, i, i}, std::nullopt);
  ASSERT_TRUE(whole.has_value());
  EXPECT_TRUE(whole->columns.empty());
}

// z ⊗ f2 ⊗ I and z ⊗ I ⊗ f2 (z : 1 row, 0 columns; f2 : 1 row, 2 columns): the piece in its columns' lowest two slots.
TEST(SharedLayoutTest, NonSquarePiece) {
  const SlotCounts z{.rows = 1, .cols = 0};
  const SlotCounts i{.rows = 1, .cols = 1};
  const SlotCounts f2{.rows = 1, .cols = 2};
  const std::optional<SlotLayout> last = slotLayout(std::vector<SlotCounts>{z, i, f2}, 2);
  ASSERT_TRUE(last.has_value());
  EXPECT_TRUE(last->columns.empty());
  const std::optional<SlotLayout> middle = slotLayout(std::vector<SlotCounts>{z, f2, i}, 1);
  ASSERT_TRUE(middle.has_value());
  const Slots columns = permuted({0, 1, 2}, middle->columns); // I is the lowest column slot: it goes to the top
  EXPECT_EQ(columns[2], 0);
  EXPECT_FALSE(middle->rows.empty());
  // a piece with more rows than columns, and rows and columns of different totals, are not read
  EXPECT_FALSE(slotLayout(std::vector<SlotCounts>{SlotCounts{.rows = 2, .cols = 1}, i}, 0).has_value());
  EXPECT_FALSE(slotLayout(std::vector<SlotCounts>{z, i}, 1).has_value());
}

} // namespace
} // namespace marble::select
