#pragma once

#include <cstdlib>

#include <gtest/gtest.h>

namespace marble::test {

// A stack overflow or a failed assertion in a deep walk fails just this test.
template <class Body> void expectChildSuccess(Body body) {
  EXPECT_EXIT(
      {
        body();
        std::_Exit(::testing::Test::HasFailure() ? EXIT_FAILURE : EXIT_SUCCESS);
      },
      ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

} // namespace marble::test
