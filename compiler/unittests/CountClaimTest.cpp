// A lemma's count claim (Select/CountClaim.h): stated, joined as a combinator joins its own gates' and its parts', and
// read at a size. A bound among them makes the whole a bound; a part's condition decides the whole at each size; exact
// claims join to exact. The sizes here are the conditions' values (1: the lemma counted the circuit, 0: it bounded it);
// tests/test_count_claims.py reads a condition that depends on the size through the whole compiler.

#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "Select/CountClaim.h"
#include "Select/Realization.h"
#include "Select/Selection.h"

namespace marble::select {
namespace {

class CountClaimTest : public ::testing::Test {
protected:
  math::XId number(std::int64_t v) { return x_.number(math::Rational(v)); }
  // The claim at a size with no parameters: exact, a bound, or the error of a condition that is neither 0 nor 1.
  std::expected<CountClaimAtSize, math::Error> at(const CountClaim &claim) { return claim.at(x_, names_); }

  math::Context ctx_;
  math::Formulas formulas_;
  math::ExactExprs x_{ctx_, formulas_};
  const math::Names names_;
};

TEST(RealizationCountClaim, ConstructionRequiresAClaim) { EXPECT_FALSE(std::is_default_constructible_v<Realization>); }

TEST_F(CountClaimTest, AStatedClaimIsReadAsStatedAtEverySize) {
  const auto exact = at(ExactCount{});
  const auto bound = at(CountBound{});
  ASSERT_TRUE(exact.has_value() && bound.has_value());
  EXPECT_TRUE(isExact(*exact));
  EXPECT_FALSE(isExact(*bound));
  EXPECT_TRUE(CountClaim(CountBound{}).boundAtEverySize());
  EXPECT_FALSE(CountClaim(ExactCount{}).boundAtEverySize());
  EXPECT_FALSE(CountClaim(ExactCountWhere{.conditions = {number(0)}}).boundAtEverySize());
}

TEST_F(CountClaimTest, AConditionDecidesTheClaimAtItsSize) {
  const auto walked = at(ExactCountWhere{.conditions = {number(1)}});
  const auto bounded = at(ExactCountWhere{.conditions = {number(1), number(0)}});
  ASSERT_TRUE(walked.has_value() && bounded.has_value());
  EXPECT_TRUE(isExact(*walked));
  EXPECT_FALSE(isExact(*bounded));
  const auto neither = at(ExactCountWhere{.conditions = {number(2)}});
  ASSERT_FALSE(neither.has_value());
  EXPECT_EQ(neither.error().code, math::ErrorCode::internal);
}

// A condition that has no value at the size (its host function returns nothing there, as a count past the meter
// does) leaves the counts a bound: the claim is never exact without having been decided.
TEST_F(CountClaimTest, AConditionWithNoValueAtTheSizeReadsAsABound) {
  const std::uint32_t undecided =
      x_.function("never-decided",
                  [](std::span<const math::Integer>, const math::Context &) { return std::optional<math::Integer>(); });
  const std::vector<math::XId> arguments{number(1)};
  const std::expected<math::XId, math::Error> condition = x_.call(undecided, arguments);
  ASSERT_TRUE(condition.has_value()) << condition.error().message; // no value is not a fault
  const auto claim = at(ExactCountWhere{.conditions = {*condition}});
  ASSERT_TRUE(claim.has_value()) << claim.error().message;
  EXPECT_FALSE(isExact(*claim));
}

// A count's value at a size (valueAt, which a size's tally reads, a count kept open among them): a host function's
// fault met evaluating it is returned, never read as a count too long to write out (which records the size as past a
// budget and goes on); nothing is kept, so a second reading asks again; a count that has a value at the size is read
// as before.
TEST_F(CountClaimTest, ACountsValueReturnsAHostFunctionsFault) {
  int calls = 0;
  const std::uint32_t f =
      x_.function("faultsAtSeven",
                  [&calls](std::span<const math::Integer> args,
                           const math::Context &) -> std::expected<std::optional<math::Integer>, math::Error> {
                    ++calls;
                    if (args[0] == math::Integer(7)) {
                      return math::internal_error("faultsAtSeven's own check failed at 7");
                    }
                    return std::optional(args[0]);
                  });
  const std::expected<math::PolyId, math::Error> n = ctx_.parse("N", math::Sort::index);
  ASSERT_TRUE(n.has_value()) << n.error().message;
  const math::XId size = x_.size(*n);
  const std::expected<math::XId, math::Error> gates = x_.call(f, std::span(&size, 1));
  ASSERT_TRUE(gates.has_value()) << gates.error().message;
  math::Names seven;
  seven.params.emplace("N", math::Integer(7));
  CountMemo atSeven;
  for (int again = 1; again <= 2; ++again) {
    const auto counted = valueAt(x_, *gates, seven, atSeven);
    ASSERT_FALSE(counted.has_value());
    EXPECT_EQ(counted.error().code, math::ErrorCode::internal);
    EXPECT_NE(counted.error().message.find("faultsAtSeven's own check failed at 7"), std::string::npos);
    EXPECT_EQ(calls, again);
  }
  math::Names eight;
  eight.params.emplace("N", math::Integer(8));
  CountMemo atEight;
  const auto counted = valueAt(x_, *gates, eight, atEight);
  ASSERT_TRUE(counted.has_value()) << counted.error().message;
  EXPECT_EQ(*counted, math::OpenInteger(math::Integer(8)));
}

// A claim at a size made with no alternative named is a bound, never an exact count.
TEST_F(CountClaimTest, AClaimAtASizeMadeByDefaultIsABound) { EXPECT_FALSE(isExact(CountClaimAtSize{})); }

TEST_F(CountClaimTest, JoinedClaimsAreExactOnlyWhereEveryOneIs) {
  const auto joined = [&](std::initializer_list<CountClaim> claims) {
    return at(CountClaim::jointly(std::vector<CountClaim>(claims)));
  };
  const CountClaim exact = ExactCount{};
  const CountClaim bound = CountBound{};
  const CountClaim walked = ExactCountWhere{.conditions = {number(1)}};
  const CountClaim bounded = ExactCountWhere{.conditions = {number(0)}};
  // each list of claims joined, and whether the join is exact
  const std::vector<std::pair<std::vector<CountClaim>, bool>> cases{
      {{exact, exact}, true},  {{exact, bound}, false},    {{bound, exact}, false},   {{bound, bound}, false},
      {{exact, walked}, true}, {{walked, bounded}, false}, {{bounded, exact}, false}, {{walked, bound}, false}};
  for (const auto &[claims, want] : cases) {
    const auto claim = at(CountClaim::jointly(claims));
    ASSERT_TRUE(claim.has_value());
    EXPECT_EQ(isExact(*claim), want);
  }
  EXPECT_TRUE(CountClaim::jointly(std::vector<CountClaim>{walked, bound}).boundAtEverySize());
  const auto none = joined({});
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(isExact(*none)); // no gates at all: none to miscount
}

} // namespace
} // namespace marble::select
