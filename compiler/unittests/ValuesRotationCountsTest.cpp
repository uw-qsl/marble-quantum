// Reading or updating a rotation-count status at a target the price record lacks is a located compiler fault, never a
// default of `decided`.
#include <cstddef>

#include <gtest/gtest.h>

#include "Select/Realization.h"

namespace marble::select {
namespace {

TEST(ValuesRotationCounts, ReadingOrUpdatingAnAbsentStatusIsAnInternalFault) {
  Values values;
  values.rotationCounts.resize(2);
  for (const auto counts :
       {Values::RotationCounts::decided, Values::RotationCounts::pending, Values::RotationCounts::upperBound}) {
    values.rotationCounts[1] = counts;
    const auto read = values.rotationCountsAt(1);
    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(*read, counts);
  }
  values.rotationCounts[0] = Values::RotationCounts::pending;
  EXPECT_TRUE(values.keepRotationBound(0).has_value());
  EXPECT_EQ(values.rotationCounts[0], Values::RotationCounts::upperBound);
  for (const std::size_t past : {std::size_t{2}, std::size_t{7}}) {
    const auto read = values.rotationCountsAt(past);
    const auto write = values.keepRotationBound(past);
    ASSERT_FALSE(read.has_value());
    ASSERT_FALSE(write.has_value());
    EXPECT_EQ(read.error().code, math::ErrorCode::internal);
    EXPECT_EQ(write.error().code, math::ErrorCode::internal);
  }
  EXPECT_EQ(values.rotationCounts.size(), 2U);
}

} // namespace
} // namespace marble::select
