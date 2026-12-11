// A target's work account survives changes in its scope's lifetime.

#include <array>

#include <gtest/gtest.h>

#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

TEST(MeterScope, AnAttemptStartsWithItsOwnFractionAndPreservesEarlierWork) {
  for (const std::uint64_t prior : std::array<std::uint64_t, 4>{0, 1, kStepOps / 2, kStepOps - 1}) {
    SCOPED_TRACE(prior);
    Context ctx(Domain{}, Budget{.compilation_steps = 1, .attempt_steps = 0});
    ASSERT_TRUE(ctx.spend_ops(SaturatingCount(prior), "earlier compilation work"));
    {
      const MeterScope attempt(ctx, ScopeKind::attempt, ctx.budget().attempt_steps);
      ASSERT_TRUE(ctx.spend_ops(SaturatingCount(1), "the first operation of an attempt"));
      ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps - 2), "the rest of its partial step"));
      EXPECT_EQ(attempt.spent(), 0U);
      const auto refused = ctx.spend_ops(SaturatingCount(1), "the operation past the attempt allowance");
      ASSERT_FALSE(refused);
      ASSERT_TRUE(refused.error().resource());
      EXPECT_EQ(refused.error().resource()->name, "attempt_steps");
    }
    ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps - prior), "later compilation work"));
    EXPECT_EQ(ctx.work_spent(), 1U);
  }
}

TEST(MeterScope, FiniteSizeWorkConsumesCompilationStepsAcrossScopes) {
  for (const auto phase : {ScopeKind::pricing, ScopeKind::circuit}) {
    SCOPED_TRACE(static_cast<int>(phase));
    for (const std::uint64_t allowance : {1U, 2U, 4U}) {
      SCOPED_TRACE(allowance);
      Context ctx(Domain{}, Budget{.compilation_steps = allowance});
      ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps - 1), "earlier compilation work"));
      {
        const MeterScope size(ctx, phase, ctx.budget().compilation_steps);
        ASSERT_TRUE(ctx.spend_ops(SaturatingCount(1), "the first operation at this size"));
        EXPECT_EQ(ctx.work_left(), allowance - 1);
      }
      {
        const MeterScope size(ctx, phase, ctx.budget().compilation_steps);
        ASSERT_TRUE(ctx.spend_ops(SaturatingCount(allowance - 1) * kStepOps, "the remaining compilation work"));
        const auto refused = ctx.spend_ops(SaturatingCount(kStepOps), "the operation past the compilation alarm");
        ASSERT_FALSE(refused);
        ASSERT_TRUE(refused.error().resource());
        EXPECT_EQ(refused.error().resource()->name, "compilation_steps");
      }
      EXPECT_EQ(ctx.work_spent(), allowance);
    }
  }
}

TEST(MeterScope, AnAlarmKeepsTheStageConstructionTargetAndChargeKind) {
  for (const bool estimate : {false, true}) {
    Context ctx(Domain{}, Budget{.compilation_steps = 2});
    const Names target{.params = {{"n", Integer(100)}}};
    const MeterSite pricing(ctx, {.stage = "pricing", .target = &target});
    ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "earlier work"));
    {
      const MeterScope scope(ctx, ScopeKind::pricing, 10);
      const MeterSite construction(ctx, {.ruleOrConstruction = "map"});
      const auto charge = SaturatingCount(2) * kStepOps;
      const bool fits =
          estimate ? ctx.fits_ops(charge, "shifted adders") : ctx.spend_ops(charge, "shifted adders").has_value();
      ASSERT_FALSE(fits);
      ASSERT_TRUE(scope.refusal());
      const auto &message = scope.refusal()->message;
      EXPECT_NE(message.find("1 charged steps at shifted adders"), std::string::npos) << message;
      EXPECT_NE(message.find("during pricing (`map`) at target n = 100"), std::string::npos) << message;
      EXPECT_NE(message.find(estimate ? "Additional work estimate: 2 steps" : "Next work charge: 2 steps"),
                std::string::npos)
          << message;
      EXPECT_NE(message.find("Raise compilation_steps to at least 3"), std::string::npos) << message;
    }
    EXPECT_EQ(ctx.work_spent(), 1U);
  }
}

TEST(MeterScope, APhaseKeepsFractionsWhenItsAccountIsReopened) {
  for (const auto kind : {ScopeKind::pricing, ScopeKind::certificate, ScopeKind::circuit}) {
    for (std::uint64_t steps = 0; steps < 4; ++steps) {
      for (const bool nested : {false, true}) {
        SCOPED_TRACE(static_cast<int>(kind));
        SCOPED_TRACE(steps);
        SCOPED_TRACE(nested);
        Context ctx;
        MeterAllowance account(kind, steps);
        const auto second = [&] {
          const MeterScope scope(ctx, account);
          EXPECT_TRUE(ctx.spend_ops(SaturatingCount(steps) * kStepOps, "the remaining whole steps"));
          EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps / 2), "the last half step"));
        };
        {
          const MeterScope scope(ctx, account);
          ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps / 2), "the first half step"));
          if (nested) {
            second();
          }
        }
        if (!nested) {
          second();
        }
        EXPECT_EQ(ctx.work_spent(), steps);
      }
    }
  }
}

TEST(MeterScope, ReenteringAnAccountThroughAnotherScopeDebitsAndCountsItOnce) {
  for (std::uint64_t steps = 2; steps < 6; ++steps) {
    for (const auto phase : {ScopeKind::attempt, ScopeKind::pricing}) {
      SCOPED_TRACE(steps);
      SCOPED_TRACE(static_cast<int>(phase));
      Context ctx;
      MeterAllowance account(phase, steps);
      {
        const MeterScope outer(ctx, account);
        const MeterScope decision(ctx, ScopeKind::decision, steps);
        const MeterScope inner(ctx, account);
        ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "the first step"));
        ASSERT_EQ(outer.spent(), 1U);
        ASSERT_TRUE(ctx.spend_ops(SaturatingCount(steps - 1) * kStepOps, "the remaining allowance"));
        EXPECT_EQ(decision.spent(), steps);
        EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "over the allowance"));
      }
      EXPECT_EQ(ctx.work_spent(), steps);
    }
  }
}

} // namespace
} // namespace marble::math
