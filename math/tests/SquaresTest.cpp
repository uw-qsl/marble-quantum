// Squares: a positive semidefinite form decides what the earlier steps
// cannot, exactly, and only what holds. The decision meter charges the sparse matrix and its elimination.

#include <array>
#include <cmath>
#include <format>
#include <string>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::growth;
using testing::kQuadratic;
using testing::read;
using testing::value_or_fail;
using testing::work_in;

SignKind kind_of(Context &ctx, const std::string &text, const Scope &scope = {}) {
  return value_or_fail(sign(ctx, read(ctx, text), scope)).kind;
}

// The corpus's six: (i - j)^2 as its canonical form, two variables and a negative coefficient.
TEST(Squares, ASquareOfADifferenceIsAtLeastZero) {
  Context ctx(domain_of("N >= 1"));
  const Scope scope({{.name = "i", .extents = {read(ctx, "N")}}, {.name = "j", .extents = {read(ctx, "N")}}});
  EXPECT_EQ(kind_of(ctx, "$i^2 - 2 * $i * $j + $j^2", scope), SignKind::nonneg);
  EXPECT_EQ(kind_of(ctx, "N^2 - 2 * N * M + M^2"), SignKind::nonneg);
  // At total degree 2 the form of (1, x): complete on ℝ^k, so it decides (i - j + 1)^2, whose -2 j steps 1 to 4 see.
  EXPECT_EQ(kind_of(ctx, "($i - $j + 1)^2", scope), SignKind::nonneg);
  EXPECT_EQ(kind_of(ctx, "(N - 2 * M)^2 + (M - 3)^2 + 1"), SignKind::nonneg);
  // Past degree 2: a semidefinite form of the degree-2 terms, every other coefficient at least 0.
  EXPECT_EQ(kind_of(ctx, "($i - $j)^2 + $i^3 + 5", scope), SignKind::nonneg);
}

// Only what holds: an indefinite form, or a negative coefficient past degree 2, is not decided nonneg by the step.
TEST(Squares, AnIndefiniteFormIsNotNonneg) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  EXPECT_NE(kind_of(ctx, "N^2 - 3 * N * M + M^2"), SignKind::nonneg); // -1 at N = M = 1
  EXPECT_NE(kind_of(ctx, "(N - M)^2 - 1"), SignKind::nonneg);         // -1 at N = M
  EXPECT_NE(kind_of(ctx, "(N - M)^2 - N^3 + 1"), SignKind::nonneg);
  EXPECT_EQ(kind_of(ctx, "N^2 - 3 * N * M + M^2"), SignKind::mixed);
}

// x0^2 + ... + x(k-1)^2 - x0 x1: k variables, k + 2 entries, positive definite.
std::string sparse(std::uint64_t k) {
  std::string out;
  for (std::uint64_t v = 0; v < k; ++v) {
    out += std::format("x{}^2 + ", v);
  }
  return out + "-1 * x0 * x1";
}

// sum of xi^2, and of (xi - xj)^2 for i < j: k variables, every entry of the matrix not 0, positive definite. Its
// cross terms are negative, so that no reading of the coefficients' signs decides it (steps 1b and 4) and the
// elimination runs.
std::string dense(std::uint64_t k) {
  std::string out = "0";
  for (std::uint64_t i = 0; i < k; ++i) {
    out += std::format(" + {} * x{}^2", k, i);
    for (std::uint64_t j = i + 1; j < k; ++j) {
      out += std::format(" - 2 * x{} * x{}", i, j);
    }
  }
  return out;
}

// An exhausted decision leaves the form's sign unknown. With room, the same form is proved.
TEST(Squares, AFormPastTheBudgetIsUndecided) {
  for (const std::uint64_t width : {8, 16, 32, 64}) {
    const std::string form = sparse(width);
    Context cut(Domain(), Budget{.decision_steps = 0});
    EXPECT_EQ(kind_of(cut, form), SignKind::unknown) << width;
    EXPECT_EQ(cut.undecided(), 1U) << width;
    Context enough;
    EXPECT_EQ(kind_of(enough, form), SignKind::nonneg) << width;
  }
}

// The input and the elimination have O(k) nonzeros, with ordered-map lookups per entry.
TEST(Squares, ASparseFormIsDecidedInLinearWork) {
  Context ctx;
  EXPECT_EQ(kind_of(ctx, sparse(400)), SignKind::nonneg);
  const auto decided = [](Context &c, std::uint64_t k) {
    const PolyId p = read(c, sparse(k));
    return work_in(c, [&] { EXPECT_TRUE(sign(c, p).has_value()); });
  };
  const std::array<std::uint64_t, 6> sizes{32, 64, 128, 256, 512, 1024};
  std::array<std::uint64_t, sizes.size()> steps{};
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    Context fresh;
    steps[i] = decided(fresh, sizes[i]);
  }
  const double slope = std::log2(static_cast<double>(steps.back()) / static_cast<double>(steps[3])) / 2;
  EXPECT_LT(slope, 1.4);
}

TEST(Squares, PreparingADenseFormUsesTheDecisionAllowance) {
  for (const std::uint64_t width : {316, 317, 400}) {
    const std::string form = dense(width);
    Context cut(Domain(), Budget{.decision_steps = 0});
    const PolyId p = read(cut, form);
    const auto before = cut.work_spent();
    EXPECT_EQ(value_or_fail(nonneg(cut, p)), Tri::unknown);
    EXPECT_EQ(cut.undecided(), 1U);
    const auto remedies = cut.decision_remedies_since(0);
    ASSERT_FALSE(remedies.empty());
    EXPECT_EQ(remedies.back().limit, knobName(Knob::decision_steps));
    // The initial coefficient scan is linear in the stored terms, even when the matrix would be dense.
    EXPECT_LT(cut.work_spent() - before, width * width);
  }
}

// k a^2 + the sum of vi^2 - a vi: an arrow, its hub a coupled to k others, positive definite. Named so that the hub
// comes first in the variables' order (`a`) or last (`zz`).
std::string arrow(std::uint64_t k, const std::string &hub) {
  std::string out = std::format("{} * {}^2", k, hub);
  for (std::uint64_t v = 0; v < k; ++v) {
    out += std::format(" + v{:04}^2 - {} * v{:04}", v, hub, v);
  }
  return out;
}

// The pivot of fewest entries first: an arrow's names change
// nothing: the hub pivots last, after its k others.
TEST(Squares, AFormsFillInDoesNotDependOnItsNames) {
  const auto decided = [](const std::string &text) {
    Context c;
    const PolyId p = read(c, text);
    return work_in(c, [&] { EXPECT_EQ(value_or_fail(sign(c, p)).kind, SignKind::nonneg); });
  };
  const std::uint64_t first = decided(arrow(200, "a"));
  const std::uint64_t last = decided(arrow(200, "zz"));
  EXPECT_LT(first, 2 * last);
  EXPECT_LT(last, 2 * first);
  Context ctx;
  EXPECT_EQ(kind_of(ctx, arrow(400, "a")), SignKind::nonneg);
}

// A dense form's elimination costs its arithmetic, cubic in its variables, charged as it runs and refused on the work
// budget.
TEST(Squares, ADenseFormsEliminationIsChargedToWork) {
  const auto decided = [](Context &c, std::uint64_t k) {
    const PolyId p = read(c, dense(k));
    return work_in(c, [&] { EXPECT_TRUE(sign(c, p).has_value()); });
  };
  EXPECT_GT(growth(decided, 32), kQuadratic);
  Context probe;
  const PolyId p = read(probe, dense(24));
  const std::uint64_t read_work = probe.work_spent();
  const std::uint64_t decide_work = testing::steps_in(probe, [&] { EXPECT_TRUE(sign(probe, p).has_value()); });
  Context ctx(Domain(), Budget{.compilation_steps = read_work + decide_work / 2});
  const std::expected<Sign, Error> refused = sign(ctx, read(ctx, dense(24)));
  ASSERT_FALSE(refused.has_value());
  EXPECT_NE(refused.error().message.find("steps of work"), std::string::npos) << refused.error().message;
  Context wide;
  EXPECT_EQ(kind_of(wide, dense(24)), SignKind::nonneg);
}

} // namespace
} // namespace marble::math
