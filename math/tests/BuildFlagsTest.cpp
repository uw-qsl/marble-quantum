// What every build of MARBLE is compiled with (cmake/MarbleFlags.cmake, cmake/MarbleDeps.cmake), tested by what the
// flags do, so that a build that lost one fails here.

#include <cstddef>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace {

// a·b + c with the product rounded first is 0 here; as one fused operation it is 2^-54. a = b = 1 + 2^-27, so
// a·b = 1 + 2^-26 + 2^-54, which rounds to 1 + 2^-26 = -c. The operands are volatile, so the compiler computes nothing.
TEST(BuildFlags, AMultiplicationAndAnAdditionAreNotFused) {
  volatile double a = 1.0 + 0x1p-27;
  volatile double b = 1.0 + 0x1p-27;
  volatile double c = -(1.0 + 0x1p-26);
  const double left = a;
  const double right = b;
  const double added = c;
  EXPECT_EQ(left * right + added, 0.0);
}

TEST(BuildFlagsDeathTest, AnIndexPastAVectorsEndStopsTheProcess) {
  std::vector<int> values(3);
  volatile std::size_t past = values.size();
  EXPECT_DEATH(
      {
        volatile int read = values[past];
        (void)read;
      },
      "");
}

TEST(BuildFlagsDeathTest, TheValueOfAnEmptyOptionalStopsTheProcess) {
  std::optional<int> none;
  volatile bool hide = true; // the compiler does not see that the optional is empty
  std::optional<int> *seen = hide ? &none : nullptr;
  EXPECT_DEATH(
      {
        volatile int read = **seen;
        (void)read;
      },
      "");
}

} // namespace
