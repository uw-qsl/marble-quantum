// find_point (Points.h): the points of the witness box where a test holds, the one
// search of the decider's witnesses and the compiler's obligations, with its cap and its meter.

#include <array>
#include <vector>

#include "FormulaFixture.h"
#include "marble/math/Points.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
class Points : public testing::FormulaFixture {
protected:
  // The first point where the polynomial `source` is 0, as "N = 3, $x = 2" in the order of the names, or "none".
  std::string where_zero(std::string_view source, const PointOptions &options = {}) {
    const std::vector<PolyId> polys = {testing::read(ctx, source)};
    const auto accept = [](std::span<const Rational> values) { return values[0].is_zero(); };
    const PointSearch found = value_or_fail(find_point(ctx, polys, scope, options, accept));
    if (!found.point.has_value()) {
      return found.searched ? "none" : "not searched";
    }
    std::string out;
    for (const Assignment::Entry &entry : found.point->entries()) {
      out += (out.empty() ? "" : ", ") + ctx.text(entry.symbol) + " = " + entry.value.text();
    }
    return out;
  }
};

TEST_F(Points, TheFirstPointOfTheBoxInItsOrder) {
  EXPECT_EQ(where_zero("N - 3"), "N = 3");
  EXPECT_EQ(where_zero("N + n - 4"), "N = 1, n = 3"); // N first, n after it
  EXPECT_EQ(where_zero("N - 9"), "none");             // the box is {1, ..., 5}
}

TEST_F(Points, AVariableRangesBelowItsExtentAtThePointsParameters) {
  EXPECT_EQ(where_zero("$x - 2"), "N = 3, $x = 2"); // x < N: the first N with an index 2
  EXPECT_EQ(where_zero("$t - 3"), "none");          // t is over Range 3
}

TEST_F(Points, TheValuesACallerAddsAndTheOnesItFixes) {
  give_extents("x", {ctx.constant(Rational(100))}); // x over Range 100
  EXPECT_EQ(where_zero("$x - 7"), "none");
  const std::vector<Integer> literals = {Integer(6), Integer(7), Integer(8)};
  EXPECT_EQ(where_zero("$x - 7", {.extra = literals}), "$x = 7");
  Assignment fixed;
  fixed.set(*ctx.param("N"), Integer(4));
  EXPECT_EQ(where_zero("N + $x - 7", {.fixed = &fixed}), "N = 4, $x = 3");
}

TEST_F(Points, AFixedVariableIsKeptWhereverItIsBelowItsExtent) {
  give_extents("x", {ctx.constant(Rational(100))}); // x over Range 100
  const auto fixed_at = [&](std::int64_t value, std::string_view source) {
    Assignment fixed;
    fixed.set(*ctx.var("x"), Integer(value));
    return where_zero(source, {.fixed = &fixed});
  };
  EXPECT_EQ(fixed_at(7, "$x - 7"), "$x = 7"); // outside {0..4} and the ends: it must not be dropped
  EXPECT_EQ(fixed_at(50, "$x - 50"), "$x = 50");
  EXPECT_EQ(fixed_at(99, "$x - 99"), "$x = 99"); // the extent's last value
  EXPECT_EQ(fixed_at(100, "$x - 100"), "none");  // not below the extent
  EXPECT_EQ(fixed_at(-1, "$x + 1"), "none");     // nor below 0
  EXPECT_EQ(fixed_at(7, "$x - 8"), "none");      // the value given, not another
  // an extent that depends on the parameters: x = 6 is below 2 N + 4 from N = 2 on
  give_extents("x", {value_or_fail(ctx.parse("2 * N + 4"))});
  EXPECT_EQ(fixed_at(6, "$x - 6"), "N = 2, $x = 6");
}

TEST_F(Points, EachVariableAlsoTakesTheLastTwoValuesOfItsExtent) {
  give_extents("x", {ctx.constant(Rational(100))}); // x over Range 100
  EXPECT_EQ(where_zero("$x - 99"), "$x = 99");
  EXPECT_EQ(where_zero("$x - 98"), "$x = 98");
  EXPECT_EQ(where_zero("$x - 97"), "none");  // the last two, not the last three
  EXPECT_EQ(where_zero("$x - 100"), "none"); // not past the extent
  // an extent that depends on the parameters: x < 2 N + 4, its top at N = 1 is 5
  give_extents("x", {value_or_fail(ctx.parse("2 * N + 4"))});
  EXPECT_EQ(where_zero("$x - 2 * N - 3"), "N = 1, $x = 5");
}

TEST_F(Points, ASiteThatReadsAConstHasNoPointToVisit) {
  const std::vector<PolyId> polys = {value_or_fail(canonical(ctx, formulas, read("@c + $x"), scope))};
  const auto accept = [](std::span<const Rational>) { return true; };
  PointSearch found;
  const std::uint64_t work =
      testing::steps_in(ctx, [&] { found = value_or_fail(find_point(ctx, polys, scope, {}, accept)); });
  EXPECT_TRUE(found.unevaluable);
  EXPECT_TRUE(found.searched);
  EXPECT_EQ(work, 0U); // decided from the polynomial: no point, not one step
  const std::vector<PolyId> plain = {testing::read(ctx, "N + 1")};
  EXPECT_GT(testing::steps_in(ctx, [&] { found = value_or_fail(find_point(ctx, plain, scope, {}, accept)); }), 0U);
}

TEST_F(Points, ABinderBodyWhoseRangeCanBeEmptyIsNotRefusedByConstruction) {
  // Σ over Range (n - 1) of a scalar atom the evaluator has no value for: at n = 1 the range is empty and the body is
  // never read, so the point has a value; where the body is read the search is marked unevaluable
  EXPECT_EQ(where_zero("isum[n - 1](im()) + n - 1"), "n = 1");
  const std::vector<PolyId> always = {testing::read(ctx, "isum[n](im())")}; // read at every point of the box (n >= 1)
  const PointSearch found =
      value_or_fail(find_point(ctx, always, scope, {}, [](std::span<const Rational>) { return true; }));
  EXPECT_FALSE(found.point.has_value());
  EXPECT_TRUE(found.unevaluable);
  const std::vector<PolyId> outside = {testing::read(ctx, "isum[n](1) + im()")}; // outside a body: by construction
  EXPECT_TRUE(
      value_or_fail(find_point(ctx, outside, scope, {}, [](std::span<const Rational>) { return true; })).unevaluable);
}

TEST_F(Points, ABoxPastTheCapIsNotSearched) {
  Context ctx2(testing::domain_of("a >= 1"));
  std::vector<PolyId> polys;
  PolyId sum = ctx2.constant(Rational(0));
  for (int i = 0; i < 9; ++i) { // nine parameters: 5^9 points of 9 terms is past 2^20
    sum = value_or_fail(ctx2.add(sum, ctx2.symbol(*ctx2.param("p" + std::to_string(i)))));
  }
  polys.push_back(sum);
  const PointSearch found =
      value_or_fail(find_point(ctx2, polys, Scope{}, {}, [](std::span<const Rational> v) { return v[0].is_zero(); }));
  EXPECT_FALSE(found.searched);
  EXPECT_FALSE(found.point.has_value());
}

TEST_F(Points, EachPointIsAStepOfTheWorkBudget) {
  Context small(testing::domain_of("n >= 1"), Budget{.compilation_steps = 20});
  const std::vector<PolyId> polys = {small.symbol(*small.param("n")), small.symbol(*small.param("m"))};
  const std::expected<PointSearch, Error> found =
      find_point(small, polys, Scope{}, {}, [](std::span<const Rational>) { return false; });
  ASSERT_FALSE(found.has_value()); // 25 points of a step each: the budget of 20 ends the box
  EXPECT_EQ(found.error().code, ErrorCode::budget_exceeded);
}

TEST_F(Points, AValueThatCannotBeEvaluatedIsSkippedAndSaid) {
  const std::vector<PolyId> polys = {value_or_fail(canonical(ctx, formulas, read("@c"), scope))};
  const PointSearch found =
      value_or_fail(find_point(ctx, polys, scope, {}, [](std::span<const Rational>) { return true; }));
  EXPECT_FALSE(found.point.has_value());
  EXPECT_TRUE(found.unevaluable);
}

// A polynomial the evaluator has no value for is the caller's exact value at a point, where the caller has one: the
// search then visits the box (the first N where the caller's value is 0), and a caller with none leaves it unevaluable.
TEST_F(Points, ACallersExactValueStandsForOneTheEvaluatorHasNone) {
  const std::vector<PolyId> polys = {value_or_fail(canonical(ctx, formulas, read("@c * N"), scope))};
  const auto accept = [](std::span<const Rational> values) { return values[0].is_zero(); };
  std::vector<Integer> asked;
  const auto exact = [&](std::size_t index, const Assignment &at) -> std::expected<std::optional<Rational>, Error> {
    EXPECT_EQ(index, 0U);
    const Integer n = *at.find(*ctx.param("N"));
    asked.push_back(n);
    return n == Integer(3) ? std::optional(Rational(0)) : std::optional(Rational(1));
  };
  const std::array<bool, 1> valued = {true};
  const PointSearch found = value_or_fail(find_point(ctx, polys, scope, {.exact = exact, .valued = valued}, accept));
  ASSERT_TRUE(found.point.has_value());
  EXPECT_EQ(*found.point->find(*ctx.param("N")), Integer(3));
  EXPECT_EQ(asked, (std::vector<Integer>{Integer(1), Integer(2), Integer(3)}));
  const auto none = [](std::size_t, const Assignment &) -> std::expected<std::optional<Rational>, Error> {
    return std::nullopt;
  };
  const PointSearch unknown = value_or_fail(find_point(ctx, polys, scope, {.exact = none, .valued = valued}, accept));
  EXPECT_FALSE(unknown.point.has_value());
  EXPECT_TRUE(unknown.unevaluable);
  // not marked: the caller is never asked, and the search knows before it walks that no point says anything
  asked.clear();
  const PointSearch unmarked = value_or_fail(find_point(ctx, polys, scope, {.exact = exact}, accept));
  EXPECT_TRUE(unmarked.unevaluable && !unmarked.point.has_value() && asked.empty());
}

TEST_F(Points, AnExactReadingRefusalEndsTheSearch) {
  const std::vector<PolyId> polys = {value_or_fail(canonical(ctx, formulas, read("@c * N"), scope))};
  const std::array<bool, 1> valued = {true};
  const auto refused = [](std::size_t, const Assignment &) -> std::expected<std::optional<Rational>, Error> {
    return fail(ErrorCode::budget_exceeded, "the exact reading was cut");
  };
  const auto accept = [](std::span<const Rational>) {
    ADD_FAILURE() << "an exact reading must supply a value before the point can be tested";
    return true;
  };
  const auto search = find_point(ctx, polys, scope, {.exact = refused, .valued = valued}, accept);
  ASSERT_FALSE(search.has_value());
  EXPECT_EQ(search.error().code, ErrorCode::budget_exceeded);
}

// A point whose value is past the bits budget says nothing of itself, and refuses nothing
// (2^(2^(m - n)) at n = 0, an obligation's search); the search goes on, and the work stays the
// compilation's.
TEST_F(Points, AValuePastTheBitsAtAPointIsSkipped) {
  Context big(testing::domain_of("N >= 1"));
  const std::vector<PolyId> polys = {
      // an opaque power, as a formula makes it: 2^(2^25) at N = 1, past 2^24 bits
      value_or_fail(canonical(big, formulas, read("2 ^ (2 ^ (31 - 6 * N)) - 4"), Scope{}))};
  const auto zero = [](std::span<const Rational> values) { return values[0].is_zero(); };
  const PointSearch found = value_or_fail(find_point(big, polys, Scope{}, {}, zero));
  ASSERT_TRUE(found.point.has_value()); // 2^(2^1) - 4 = 0 at N = 5
  EXPECT_EQ(found.point->find(*big.param("N"))->text(), "5");
  EXPECT_TRUE(found.unevaluable); // a point was skipped: no "none" may be read from such a search
  const std::vector<PolyId> later = {testing::read(big, "N - 3")}; // the context goes on: no refusal stuck to it
  EXPECT_TRUE(value_or_fail(find_point(big, later, Scope{}, {}, zero)).point.has_value());
  Context small(testing::domain_of("N >= 1"), Budget{.compilation_steps = 3});
  const std::vector<PolyId> work = {testing::read(small, "N - 9")};
  const std::expected<PointSearch, Error> out = find_point(small, work, Scope{}, {}, zero);
  ASSERT_FALSE(out.has_value()); // the work is the compilation's: a budget of 3 ends the box, inside a probe or not
  EXPECT_EQ(out.error().code, ErrorCode::budget_exceeded);
}

} // namespace
} // namespace marble::math
