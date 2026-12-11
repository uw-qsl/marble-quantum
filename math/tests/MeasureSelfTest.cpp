// The measure build's self-test (Measure.h; built with MARBLE_MEASURE_SELFTEST only): a loop that charges no step,
// switched on in Context::parse, makes a growth test on the compiler's count fail while the same test on steps
// passes. It proves the instrument can fail, as MARBLE_ASAN_SELFTEST's pass proves the sanitizer can.
#include <cstdint>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include "TestUtil.h"

namespace marble::math {
namespace {

using testing::growth;
using testing::kLinear;
using testing::read;
using testing::sum_of;

// The steps of reading a sum of `n` names: the meter's count, which the self-test's loop does not charge.
std::uint64_t steps_of_reading(std::uint64_t n) {
  Context ctx;
  (void)read(ctx, sum_of("x", static_cast<int>(n)));
  return ctx.work_spent();
}

// The switch, off again however the test ends.
class UnmeteredLoopOn {
public:
  UnmeteredLoopOn() { run_unmetered_loop_in_parse(true); }
  ~UnmeteredLoopOn() { run_unmetered_loop_in_parse(false); }
  UnmeteredLoopOn(const UnmeteredLoopOn &) = delete;
  UnmeteredLoopOn &operator=(const UnmeteredLoopOn &) = delete;
};

TEST(MeasureSelfTest, AGrowthTestOnTheCompilersCountFailsOnALoopThatChargesNoStep) {
  const auto reading = [](Context &ctx, std::uint64_t n) { (void)read(ctx, sum_of("x", static_cast<int>(n))); };
  constexpr std::uint64_t kSummands = 1'000;
  EXPECT_LT(growth(reading, kSummands), kLinear) << "reading a sum is linear in its summands";
  const UnmeteredLoopOn on; // the loop visits every pair of tokens: the doubling's work is near 4 times
  EXPECT_NONFATAL_FAILURE(EXPECT_LT(growth(reading, kSummands), kLinear), "kLinear");
  EXPECT_LT(static_cast<double>(steps_of_reading(2 * kSummands)) / static_cast<double>(steps_of_reading(kSummands)),
            kLinear)
      << "the loop charges no step: steps alone cannot see it";
}

} // namespace
} // namespace marble::math
