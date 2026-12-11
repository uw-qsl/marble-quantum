// The compiler's count (Measure.h): in the measure build it grows with the work done and does not count its own
// reading, and the cost helpers (TestUtil.h) read it; in every other build it is 0 and the helpers read steps.
#include <cstdint>

#include <gtest/gtest.h>

#include "TestUtil.h"

namespace marble::math {
namespace {

using testing::read;
using testing::sum_of;

TEST(CompilersCount, GrowsWithTheWorkInTheMeasureBuildAndIsZeroElsewhere) {
  const std::uint64_t before = compiler_count();
  Context ctx;
  (void)read(ctx, sum_of("x", 200));
  const std::uint64_t after = compiler_count();
  if constexpr (kCompilerCounts) {
    EXPECT_GT(after, before + 200) << "reading 200 summands runs MARBLE's code at least once each";
  } else {
    EXPECT_EQ(before, 0U);
    EXPECT_EQ(after, 0U);
  }
}

// Reading the count runs no counted code: two readings with nothing between them agree.
TEST(CompilersCount, ItsReadingIsNotCounted) {
  const std::uint64_t first = compiler_count();
  const std::uint64_t second = compiler_count();
  EXPECT_EQ(first, second);
}

// The work of `read` measured from inside the step: in the measure build its compiler's count (reading the count runs
// no counted code, ItsReadingIsNotCounted), elsewhere its steps (reading those runs code the measure build counts).
template <class Read> std::uint64_t measured_inside(Context &ctx, Read &&read) {
  if constexpr (kCompilerCounts) {
    const std::uint64_t before = compiler_count();
    read();
    return compiler_count() - before;
  } else {
    const std::uint64_t before = ctx.work_spent();
    read();
    return ctx.work_spent() - before;
  }
}

// work_of and work_in read the compiler's count in the measure build and the steps elsewhere.
TEST(CompilersCount, TheCostHelpersReadItInTheMeasureBuildAndStepsElsewhere) {
  std::uint64_t inside = 0;
  const std::uint64_t work = testing::work_of(
      [&](Context &ctx) { inside = measured_inside(ctx, [&] { (void)read(ctx, sum_of("x", 200)); }); });
  EXPECT_GT(inside, 0U);
  EXPECT_EQ(work, inside);
  Context ctx;
  std::uint64_t insideIn = 0;
  const std::uint64_t workIn =
      testing::work_in(ctx, [&] { insideIn = measured_inside(ctx, [&] { (void)read(ctx, sum_of("y", 200)); }); });
  EXPECT_GT(insideIn, 0U);
  EXPECT_EQ(workIn, insideIn);
}

} // namespace
} // namespace marble::math
