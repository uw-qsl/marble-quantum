// A lookup map's plan (Construct/LookupMapPlan.h) on the request's domain: an indicator the domain decides is the
// number it is decided to be, so the costs the lemma prints from the plan read 1 or 0 there, and only an indicator
// the domain leaves open stays symbolic. Example: y ← y + offsets[z] mod 2^n has a destination of n bits, active on a
// request from n = 1 (the plan's activity is 1) and positive(n) on one from n = 0, where the destination has no bit.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "Construct/LookupMapPlan.h"
#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::construct::lookup_map {
namespace {

class LookupMapPlanTest : public ::testing::Test {
protected:
  explicit LookupMapPlanTest(std::string_view domain) : ctx_(*math::Domain::parse(domain)) {}

  math::XId size(std::string_view text) { return x_.size(*ctx_.parse(text)); }
  math::XId number(std::int64_t value) { return x_.number(math::Rational(value)); }
  // offsets (1, 3, 0) read at an index of 2 bits, added mod 2^bits
  ConstructionPlan planOf(std::string_view bits) {
    const std::vector<math::XId> offsets{number(1), number(3), number(0)};
    return plan(x_, size(bits), number(2), std::nullopt, offsets);
  }
  // Every formula of the plan, as the lemma reads them.
  [[nodiscard]] std::string text(const ConstructionPlan &p) const {
    std::string out = x_.text(p.active) + "; " + x_.text(p.indexHasBits) + "; " + x_.text(p.lookupTemporaries) + "; " +
                      x_.text(p.modularAddition);
    for (const Entry &entry : p.entries) {
      out += "; " + x_.text(entry.active) + "; " + x_.text(entry.equalityTemporaries);
    }
    return out;
  }

  math::Context ctx_;
  math::Formulas formulas_;
  math::ExactExprs x_{ctx_, formulas_};
};

class FromOne : public LookupMapPlanTest {
protected:
  FromOne() : LookupMapPlanTest("n >= 1") {}
};

class FromZero : public LookupMapPlanTest {
protected:
  FromZero() : LookupMapPlanTest("n >= 0") {}
};

TEST_F(FromOne, ADestinationOfAtLeastOneBitEverywhereIsActiveAsTheNumberOne) {
  const ConstructionPlan p = planOf("n");
  EXPECT_EQ(x_.text(p.active), "1");
  ASSERT_EQ(p.entries.size(), 3U);
  EXPECT_EQ(x_.text(p.entries[0].active), "1");
  EXPECT_EQ(x_.text(p.entries[1].active), "1");
  EXPECT_EQ(x_.text(p.entries[2].active), "0"); // a zero offset adds nothing
  EXPECT_EQ(x_.text(p.lookupTemporaries), "1"); // the equality chain's one AND
  EXPECT_EQ(text(p).find("positive"), std::string::npos) << text(p);
}

TEST_F(FromZero, ADestinationThatMayHaveNoBitKeepsItsIndicator) {
  const ConstructionPlan p = planOf("n");
  EXPECT_EQ(x_.text(p.active), "positive(n)");
  ASSERT_EQ(p.entries.size(), 3U);
  EXPECT_EQ(x_.text(p.entries[0].active), "positive(n)");
  EXPECT_EQ(x_.text(p.entries[2].active), "0");
  EXPECT_NE(x_.text(p.lookupTemporaries).find("positive(n)"), std::string::npos) << x_.text(p.lookupTemporaries);
}

// A width the domain proves below one bit at every point (1 − n at n ≥ 1, at most 0): no entry and no scratch.
TEST_F(FromOne, ADestinationWithoutABitEverywhereIsInactive) {
  const ConstructionPlan p = planOf("1 - n");
  EXPECT_EQ(x_.text(p.active), "0");
  for (const Entry &entry : p.entries) {
    EXPECT_EQ(x_.text(entry.active), "0");
    EXPECT_EQ(x_.text(entry.equalityTemporaries), "0");
  }
  EXPECT_EQ(x_.text(p.lookupTemporaries), "0");
}

} // namespace
} // namespace marble::construct::lookup_map
