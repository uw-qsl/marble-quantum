// Where a budget applies: a formula's own, read without a Context; a cut's, its compilation's meter; and an operation
// that goes on after a refusal it met, which still ends cleanly with that refusal.

#include <functional>
#include <optional>
#include <string>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Interval.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::refused;
using testing::value_or_fail;

// parse_formula takes no Context: a budget of its own, its nodes and bits.
TEST(Budgets, AFormulaIsReadWithinItsOwnBudget) {
  Formulas formulas;
  EXPECT_TRUE(refused(parse_formula(formulas, "sum $k : Range n. ($k + 1)^2", Budget{.value_size = 3}), "value_size"));
  EXPECT_TRUE(parse_formula(formulas, "sum $k : Range n. ($k + 1)^2", Budget{.value_size = 100}).has_value());
}

// A cut's Context shares its compilation's meter: work and nodes count together, a cut's nodes come back when it goes,
// and a refusal in a cut ends the compilation.
TEST(Budgets, ACutSharesItsCompilationsMeter) {
  Context ctx(domain_of("n >= 0"));
  const std::uint64_t before = ctx.nodes_held();
  {
    Context cut(domain_of("n >= 5"), ctx);
    (void)value_or_fail(cut.parse("(n + 1)^20"));
    EXPECT_GT(ctx.nodes_held(), before);
    EXPECT_GT(ctx.work_spent(), 0U);
  }
  EXPECT_EQ(ctx.nodes_held(), before);
  Context small(Domain(), Budget{.compilation_steps = 100});
  {
    Context cut(domain_of("n >= 5"), small);
    EXPECT_TRUE(refused(cut.parse("(n + m + 1)^30")));
  }
  EXPECT_TRUE(refused(small.parse("n + 1")));
}

// An operation that meets a refusal goes on to its next charge, reading parameters as it goes: their symbols must not
// depend on the meter (an unchecked refusal at each work budget below what it needs, a crash).
TEST(Budgets, AnOperationGoesOnCleanlyAfterARefusal) {
  using Run = std::function<std::optional<Error>(Context &, Formulas &)>;
  const auto formula = [](const char *text, auto op) -> Run {
    return [text, op](Context &ctx, Formulas &formulas) -> std::optional<Error> {
      const auto out = op(ctx, formulas, value_or_fail(parse_formula(formulas, text)));
      return out.has_value() ? std::nullopt : std::optional(out.error());
    };
  };
  const auto canon = [](Context &ctx, Formulas &formulas, ExprId e) { return canonical(ctx, formulas, e); };
  const auto range = [](Context &ctx, Formulas &formulas, ExprId e) { return interval(ctx, formulas, e); };
  const std::vector<std::pair<const char *, Run>> runs = {
      {"canonical", formula("(n + 1) * (m + 2) + n * m * n", canon)},
      {"interval", formula("(2^(n + 2) + 3) mod 7", range)},
      {"a parameter's powers",
       [](Context &ctx, Formulas &) -> std::optional<Error> {
         const auto p = ctx.parse("(d^n + 1) * (d^m + 1)", Sort::scalar);
         return p.has_value() ? std::nullopt : std::optional(p.error());
       }},
  };
  const char *const domain = "n >= 1, m >= 0, d >= 1";
  for (const auto &[name, run] : runs) {
    Context full(domain_of(domain));
    Formulas formulas;
    ASSERT_FALSE(run(full, formulas).has_value()) << name;
    for (std::uint64_t steps = 0; steps < full.work_spent(); ++steps) {
      Context ctx(domain_of(domain), Budget{.compilation_steps = steps});
      Formulas own;
      const std::optional<Error> error = run(ctx, own);
      EXPECT_FALSE(ctx.internal_error().has_value()) << name << " at " << steps << " steps";
      if (error.has_value()) {
        EXPECT_EQ(error->code, ErrorCode::budget_exceeded) << name << " at " << steps << " steps: " << error->message;
      }
    }
  }
}

} // namespace
} // namespace marble::math
