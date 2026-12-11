// A value at a point (PointValues.h), which refutes an equality before any canonical form: the point lies where the
// compared forms are equal, in the scope and the domain, and its work is charged by the sizes of its numbers before
// they are reduced or built: a residue costs its number's digits, a power its bits. A charge per node would let a
// million-digit number be reduced for nothing.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "Metered.h"
#include "PointValues.h"
#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"
#include "marble/math/Scope.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

// A bracket its scope proves is 1 is equal to 1 under every scope, in both orders: a refutation is made only at a point
// of the scope, also where an extent can be at most 0 somewhere on the domain's minima (n - m, (N - 13)^2) and under a
// constraint the point does not read. The last scope, whose extent is at least 0, is a control.
TEST(PointValues, ABracketItsScopeProvesIsEqualToOneUnderEveryScope) {
  struct Example {
    std::string_view domain;
    std::string_view extent;
  };
  for (const auto &[domain, extent] :
       std::initializer_list<Example>{{.domain = "n >= 1, m >= 1", .extent = "n - m"},
                                      {.domain = "n >= 1, m >= 1, n - m >= 1", .extent = "n - m"},
                                      {.domain = "n >= 9, m >= 1", .extent = "n - m"},
                                      {.domain = "N >= 0", .extent = "N^2 - 26*N + 169"},
                                      {.domain = "a >= 1, b >= 1", .extent = "a * b - b"}}) {
    SCOPED_TRACE(std::format("{} on {}", extent, domain));
    Context ctx(testing::domain_of(domain));
    Formulas formulas;
    const Scope scope({{.name = "x", .extents = {value_or_fail(ctx.parse(extent))}}});
    const ExprId bracket = value_or_fail(parse_formula(formulas, std::format("[$x < {}]", extent)));
    const ExprId one = value_or_fail(parse_formula(formulas, "1"));
    ASSERT_EQ(ctx.constant_value(value_or_fail(canonical(ctx, formulas, bracket, scope))), Rational(1));
    EXPECT_TRUE(value_or_fail(equal(ctx, formulas, bracket, one, scope)));
    EXPECT_TRUE(value_or_fail(equal(ctx, formulas, one, bracket, scope)));
  }
}

// The work of `ask` on each rung and the slope of the upper half, log2 of the top over the middle per doubling.
template <class Ask> double upperSlope(const std::vector<std::uint64_t> &rungs, Ask &&ask, std::string &table) {
  std::vector<std::uint64_t> work;
  for (const std::uint64_t rung : rungs) {
    Context ctx;
    Formulas formulas;
    work.push_back(ask(ctx, formulas, rung));
    table += std::format("{}: {} steps; ", rung, work.back());
  }
  const std::size_t middle = work.size() / 2;
  EXPECT_GT(work[middle], 0U) << "nothing charged: " << table;
  if (work[middle] == 0) {
    return 0;
  }
  return std::log2(static_cast<double>(work.back()) / static_cast<double>(work[middle])) /
         static_cast<double>(work.size() - 1 - middle);
}

// A number's residue at the point is charged by its digits: a number of d nines against 0, refuted at the point, costs
// work linear in d. The work is the number library's, so it is read as the meter's steps in every build: the measure
// build's count is of MARBLE's own code and does not see it.
TEST(PointValues, AResidueIsChargedByItsNumbersDigits) {
  std::string table;
  const double slope = upperSlope(
      {std::uint64_t{1} << 16U, std::uint64_t{1} << 17U, std::uint64_t{1} << 18U, std::uint64_t{1} << 19U,
       std::uint64_t{1} << 20U},
      [](Context &ctx, Formulas &formulas, std::uint64_t digits) {
        const ExprId huge = value_or_fail(parse_formula(formulas, std::string(digits, '9')));
        const ExprId zero = value_or_fail(parse_formula(formulas, "0"));
        return testing::steps_in(ctx, [&] { EXPECT_FALSE(value_or_fail(equal(ctx, formulas, huge, zero))); });
      },
      table);
  EXPECT_GE(slope, 0.75) << table;
  EXPECT_LE(slope, 1.25) << table;
}

// Under a work budget of no steps, the residue of a number of 10^5 digits is refused, not answered for nothing.
TEST(PointValues, AResiduePastTheWorkBudgetIsRefused) {
  Budget budget;
  budget.compilation_steps = 0;
  Formulas formulas;
  const ExprId huge = value_or_fail(parse_formula(formulas, std::string(100'000, '9')));
  const ExprId zero = value_or_fail(parse_formula(formulas, "0"));
  Context ctx(Domain(), budget);
  const std::expected<bool, Error> answer = equal(ctx, formulas, huge, zero);
  ASSERT_FALSE(answer.has_value()) << "answered " << *answer << " in " << ctx.work_spent() << " steps";
  EXPECT_EQ(answer.error().code, ErrorCode::budget_exceeded) << answer.error().message;
}

// A power at the point is charged by its bits before it is built: [3^k < 1] against 0 costs work about linear in k
// (a power by squaring, its last product near-linear in its size). The meter's steps in every build, as above.
TEST(PointValues, APowerIsChargedByItsBits) {
  std::string table;
  const double slope = upperSlope(
      {std::uint64_t{1} << 14U, std::uint64_t{1} << 15U, std::uint64_t{1} << 16U, std::uint64_t{1} << 17U,
       std::uint64_t{1} << 18U},
      [](Context &ctx, Formulas &formulas, std::uint64_t k) {
        const ExprId bracket = value_or_fail(parse_formula(formulas, std::format("[3^{} < 1]", k)));
        const ExprId zero = value_or_fail(parse_formula(formulas, "0"));
        return testing::steps_in(ctx, [&] { EXPECT_TRUE(value_or_fail(equal(ctx, formulas, bracket, zero))); });
      },
      table);
  EXPECT_GE(slope, 0.75) << table;
  EXPECT_LE(slope, 1.5) << table;
}

// The point is moved into the domain's constraints (PointValues.h, lies_in_domain): on N, n, m >= 1 with n - m >= 1, a
// constraint on parameters the formulas do not read, products that differ are refuted at the point in work linear in
// their factors, as on the minima alone, where skipping the point would multiply them out.
TEST(PointValues, UnequalProductsOnAConstrainedDomainAreRefutedInLinearWork) {
  const auto steps = [](std::string_view domain, unsigned k) {
    Context ctx(testing::domain_of(domain));
    Formulas formulas;
    std::string left;
    std::string right;
    for (unsigned m = 0; m < k; ++m) {
      left += std::format("{}($x + {})", m == 0 ? "" : " * ", 17 + m);
      right += std::format("{}($x + {})", m == 0 ? "" : " * ", 18 + m);
    }
    const Scope scope({{.name = "x", .extents = {value_or_fail(ctx.parse("N"))}}});
    const ExprId a = value_or_fail(parse_formula(formulas, left));
    const ExprId b = value_or_fail(parse_formula(formulas, right));
    return testing::work_in(ctx, [&] { EXPECT_FALSE(value_or_fail(equal(ctx, formulas, a, b, scope))); });
  };
  constexpr std::string_view kConstrained = "N >= 1, n >= 1, m >= 1, n - m >= 1";
  const std::uint64_t middle = steps(kConstrained, 64);
  const std::uint64_t top = steps(kConstrained, 128);
  EXPECT_LE(top, (5 * std::max<std::uint64_t>(middle, 1) / 2) + 64) << middle << " then " << top;
  EXPECT_LE(top, (4 * steps("N >= 1, n >= 1, m >= 1", 128)) + 64) << top;
}

// The point lies in the domain: a linear constraint far above the minima moves a parameter up until it holds, so a
// bracket on it is 1 at the point; a constraint with no term of one parameter that fails at the point leaves the point
// out of the domain, and then nothing is refuted there.
TEST(PointValues, ThePointIsMovedIntoLinearConstraintsAndOnlyThere) {
  {
    Context ctx(testing::domain_of("n >= 1, m >= 1, n - 2 * m >= 1000"));
    Formulas formulas;
    const Scope scope;
    detail::PointValues point(&ctx, &formulas, &scope, &detail::meter_of(ctx));
    EXPECT_TRUE(value_or_fail(point.lies_in_domain()));
    const ExprId holds = value_or_fail(parse_formula(formulas, "[n - 2 * m >= 1000]"));
    EXPECT_EQ(value_or_fail(point.modular(holds)), std::optional<std::uint64_t>(1));
  }
  {
    Context ctx(testing::domain_of("n >= 1, m >= 1, n * m >= 1000000"));
    const Formulas formulas;
    const Scope scope;
    detail::PointValues point(&ctx, &formulas, &scope, &detail::meter_of(ctx));
    EXPECT_FALSE(value_or_fail(point.lies_in_domain()));
  }
}

// A constraint that is no polynomial in the parameters (a size's 0^n, which a formula reads and a polynomial does
// not) places no point: the point is outside the domain as far as it is known, which is an answer, never an error,
// and equal then decides by its other means, in both orders.
TEST(PointValues, AConstraintThatIsNoPolynomialPlacesNoPointAndRefutesNothing) {
  Context ctx(testing::domain_of("n >= 0, 3 - 2 * 0^n >= 1"));
  Formulas formulas;
  const Scope scope({{.name = "x", .extents = {value_or_fail(ctx.parse("n + 2"))}}});
  {
    detail::PointValues point(&ctx, &formulas, &scope, &detail::meter_of(ctx));
    const std::expected<bool, Error> placed = point.lies_in_domain();
    ASSERT_TRUE(placed.has_value()) << placed.error().message;
    EXPECT_FALSE(*placed);
  }
  const ExprId a = value_or_fail(parse_formula(formulas, "($x + 1) * ($x + 2)"));
  const ExprId b = value_or_fail(parse_formula(formulas, "($x + 2) * ($x + 1)"));
  const ExprId c = value_or_fail(parse_formula(formulas, "($x + 2) * ($x + 3)"));
  using Case = std::tuple<ExprId, ExprId, bool>;
  for (const auto &[left, right, same] :
       std::initializer_list<Case>{{a, b, true}, {b, a, true}, {a, c, false}, {c, a, false}}) {
    const std::expected<bool, Error> answer = equal(ctx, formulas, left, right, scope);
    ASSERT_TRUE(answer.has_value()) << answer.error().message;
    EXPECT_EQ(*answer, same);
  }
}

} // namespace
} // namespace marble::math
