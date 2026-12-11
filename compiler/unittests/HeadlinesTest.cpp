// The headlines' rule between two results that share no target size with values (Select/Selection.h's
// beforeWithoutSharedSize, which Selector's best reads): a result priced further is first, so a result priced nowhere
// never heads one priced somewhere, even one whose α alone was priced (its counts past a budget). Best keeps the member
// it holds unless another is first by the rule, so an "unknown" there left the head to the canonical order, which puts
// two results past a budget at every size by their efficient mark and their text: a result priced nowhere could head.

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Select/Selection.h"

namespace marble::select {
namespace {

using math::Truth;

struct World {
  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  std::vector<std::size_t> order{0}; // one target size
};

// A result at one target size: its values there (α `alpha`), its α alone (its counts past a budget), or nothing.
Values withValues(World &w, std::int64_t alpha) {
  return Values{.alpha = {w.x.number(math::Rational(alpha))},
                .alphaBounds = {std::nullopt},
                .t = {math::Integer(4)},
                .r = {math::Integer(2)},
                .qubits = {math::Integer(3)},
                .gates = {math::Integer(9)},
                .cliffords = {math::Integer(0)},
                .rotationCounts = {Values::RotationCounts::decided},
                .past = {std::nullopt},
                .alphaOnly = {false},
                .openCounts = {std::nullopt},
                .countsAreExact = {true},
                .found = false,
                .open = {Values::Open::none}};
}

Values alphaAlone(World &w, std::int64_t alpha) {
  Values v = withValues(w, alpha);
  v.past = {std::string("a value past a budget: the counts")};
  v.alphaOnly = {true};
  return v;
}

Values pricedNowhere(World &w) {
  Values v = withValues(w, 0);
  v.past = {std::string("a value past a budget: the pricing")};
  return v;
}

TEST(Headlines, AResultPricedFurtherIsFirst) {
  World w;
  const Values values = withValues(w, 5);
  const Values alpha = alphaAlone(w, 3);
  const Values nowhere = pricedNowhere(w);
  EXPECT_EQ(values.howPriced(), Values::HowPriced::values);
  EXPECT_EQ(alpha.howPriced(), Values::HowPriced::alphaAlone);
  EXPECT_EQ(nowhere.howPriced(), Values::HowPriced::nowhere);
  for (const bool cost : {false, true}) {
    EXPECT_EQ(beforeWithoutSharedSize(alpha, nowhere, cost, w.order, w.x), Truth::yes) << cost;
    EXPECT_EQ(beforeWithoutSharedSize(nowhere, alpha, cost, w.order, w.x), Truth::unknown) << cost;
    EXPECT_EQ(beforeWithoutSharedSize(values, nowhere, cost, w.order, w.x), Truth::yes) << cost;
    EXPECT_EQ(beforeWithoutSharedSize(values, alpha, cost, w.order, w.x), Truth::yes) << cost;
    EXPECT_EQ(beforeWithoutSharedSize(alpha, values, cost, w.order, w.x), Truth::unknown) << cost;
    EXPECT_EQ(beforeWithoutSharedSize(nowhere, pricedNowhere(w), cost, w.order, w.x), Truth::unknown) << cost;
  }
}

// Of two priced by their α alone, the least α first for the α headline; the cost headline has no cost to compare.
TEST(Headlines, TwoPricedByTheirAlphaAloneAreOrderedByAlpha) {
  World w;
  const Values less = alphaAlone(w, 2);
  const Values more = alphaAlone(w, 7);
  EXPECT_EQ(beforeWithoutSharedSize(less, more, false, w.order, w.x), Truth::yes);
  EXPECT_EQ(beforeWithoutSharedSize(more, less, false, w.order, w.x), Truth::unknown);
  EXPECT_EQ(beforeWithoutSharedSize(less, more, true, w.order, w.x), Truth::unknown);
  EXPECT_EQ(beforeWithoutSharedSize(more, less, true, w.order, w.x), Truth::unknown);
}

} // namespace
} // namespace marble::select
