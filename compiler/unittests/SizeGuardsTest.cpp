// Certificate work is cumulative within a target and guarded independently across targets.

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "Select/SizeGuards.h"

namespace marble::select {
namespace {

TEST(SizeGuards, ASizesScopesShareItsGuard) {
  math::Context ctx;
  SizeGuards guards(1'000, 3);
  {
    const math::MeterScope scope(ctx, guards.certificate(0));
    EXPECT_EQ(ctx.work_left(), 1'000U);
    ASSERT_TRUE(ctx.spend_ops(math::SaturatingCount(600) * math::kStepOps, "building the first proof"));
  }
  {
    const math::MeterScope scope(ctx, guards.certificate(0));
    EXPECT_EQ(ctx.work_left(), 400U);
    EXPECT_FALSE(ctx.spend_ops(math::SaturatingCount(600) * math::kStepOps, "an unaffordable result"));
    EXPECT_EQ(ctx.work_left(), 0U);
  }
  for (const std::size_t k : {1U, 2U}) {
    const math::MeterScope scope(ctx, guards.certificate(k));
    EXPECT_EQ(ctx.work_left(), 1'000U);
  }
}

TEST(SizeGuards, EachSizesCertificateHasAGuardOfItsOwn) {
  math::Context ctx;
  SizeGuards guards(2'000, 3);
  for (std::size_t k = 0; k < 3; ++k) {
    const math::MeterScope scope(ctx, guards.certificate(k));
    EXPECT_EQ(ctx.work_left(), 2'000U);
  }
  {
    const math::MeterScope scope(ctx, guards.certificate(0));
    EXPECT_FALSE(ctx.spend_ops(math::SaturatingCount(2'500) * math::kStepOps, "an unaffordable certificate"));
    EXPECT_EQ(ctx.work_left(), 0U);
  }
  {
    const math::MeterScope scope(ctx, guards.certificate(1));
    EXPECT_EQ(ctx.work_left(), 2'000U);
  }
  {
    math::MeterAllowance pricing(math::ScopeKind::pricing);
    const math::MeterScope scope(ctx, pricing);
    EXPECT_EQ(ctx.work_left(), ctx.budget().compilation_steps);
  }
  SizeGuards one(2'000, 1);
  const math::MeterScope scope(ctx, one.certificate(0));
  EXPECT_EQ(ctx.work_left(), 2'000U);
}

TEST(SizeGuards, AHugeBudgetCannotWrap) {
  constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
  math::Context ctx;
  SizeGuards guards(kMost, 4);
  {
    const math::MeterScope scope(ctx, guards.certificate(3));
    EXPECT_EQ(ctx.work_left(), kMost);
    ASSERT_TRUE(ctx.spend_ops(math::SaturatingCount(kMost) * math::kStepOps, "a full allowance"));
  }
  const math::MeterScope reopened(ctx, guards.certificate(3));
  EXPECT_FALSE(ctx.spend_ops(math::SaturatingCount(math::kStepOps), "past the full allowance"));
  EXPECT_EQ(ctx.work_left(), 0U);
}

} // namespace
} // namespace marble::select
