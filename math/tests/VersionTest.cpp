#include "marble/math/Version.h"

#include <gtest/gtest.h>

TEST(Version, NamesFlint) { EXPECT_NE(marble::math::version().find("FLINT 3."), std::string::npos); }
