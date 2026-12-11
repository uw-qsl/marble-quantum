#pragma once

// Runs a test's body on a thread with a stack of a chosen size: a walk on the explicit stack fits a small one, and a
// native recursion past it ends the process. Call it inside test::expectChildSuccess (IsolatedTest.h), so that an
// overflow fails the test alone.

#include <cstddef>
#include <functional>

#include <pthread.h>

#include <gtest/gtest.h>

#include "marble/math/ThreadCaches.h"

namespace marble::test {

// A secondary thread's stack on macOS, the least stack a platform MARBLE is built for gives a thread.
inline constexpr std::size_t kSmallStack = std::size_t{512} << 10U;

inline void runOnAStack(std::size_t bytes, const std::function<void()> &body) {
  pthread_attr_t attributes;
  ASSERT_EQ(pthread_attr_init(&attributes), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attributes, bytes), 0);
  pthread_t thread{};
  const auto run = [](void *function) -> void * {
    (*static_cast<const std::function<void()> *>(function))();
    math::release_number_caches_of_this_thread(); // per thread, freed only by the thread that made them
    return nullptr;
  };
  ASSERT_EQ(pthread_create(&thread, &attributes, run, const_cast<std::function<void()> *>(&body)), 0);
  EXPECT_EQ(pthread_join(thread, nullptr), 0);
  EXPECT_EQ(pthread_attr_destroy(&attributes), 0);
}

inline void runOnASmallStack(const std::function<void()> &body) { runOnAStack(kSmallStack, body); }

} // namespace marble::test
