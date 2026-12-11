#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>

#include <sys/resource.h>

#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "marble/math/TraversalFrame.h"

namespace marble {
namespace {

struct Request {
  int remaining;
  std::shared_ptr<int> lifetime = std::make_shared<int>(0);

  explicit Request(int depth) : remaining(depth) {}
  // Creating an independent lifetime token for the new request can throw. Its one move, in the parent's co_await, is
  // inside the parent's coroutine, whose promise keeps the exception.
  // NOLINTNEXTLINE(performance-noexcept-move-constructor,bugprone-exception-escape)
  Request(Request &&other) : remaining(other.remaining) {}
};

using BorrowingWalk = TraversalFrame<Request, bool>;

BorrowingWalk borrowRequest(int depth, std::weak_ptr<int> lifetime) {
  const bool alive = !lifetime.expired();
  if (depth == 0) {
    co_return alive;
  }
  const bool child = co_await Request(depth - 1);
  co_return child && alive && !lifetime.expired();
}

TEST(TraversalFrame, AChildCanBorrowItsParentsRequest) {
  for (const int depth : {0, 1, 128}) {
    EXPECT_TRUE(BorrowingWalk::run(Request(depth), [](const Request &request) {
      return borrowRequest(request.remaining, request.lifetime);
    })) << depth;
  }
}

struct alignas(64) AlignedAnswer {
  int value;
};

Traversal<AlignedAnswer> alignedAnswer(int value) { co_return AlignedAnswer{.value = value}; }

Traversal<int> alignedWalk(int remaining) {
  if (remaining == 0) {
    co_return 0;
  }
  const AlignedAnswer child = co_await [remaining] {
    auto frame = alignedAnswer(remaining);
    constexpr auto alignment = alignof(Traversal<AlignedAnswer>::promise_type);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(&frame.state()) % alignment, 0U);
    return frame;
  };
  const int rest = co_await visit(&alignedWalk, remaining - 1);
  co_return child.value + rest;
}

TEST(TraversalFrameDeathTest, PooledPromisesKeepTheirAlignmentAcrossMixedFrames) {
  test::expectChildSuccess([&] {
    constexpr int depth = 64;
    EXPECT_EQ(Traversal<int>::run(visit(&alignedWalk, depth)), depth * (depth + 1) / 2);
  });
}

struct DestructionOrder {
  int next = 0;
  bool ordered = true;
};

struct ActiveVisit {
  DestructionOrder &order;
  int depth;

  ~ActiveVisit() { order.ordered &= order.next++ == depth; }
};

struct Failure : std::exception {};

Traversal<std::unique_ptr<int>> answer(int depth) { co_return std::make_unique<int>(depth); }

Traversal<bool> unwind(int remaining, DestructionOrder &order, bool exceptional) {
  const ActiveVisit active{.order = order, .depth = remaining};
  if (remaining == 0) {
    if (exceptional) {
      co_return co_await []() -> Traversal<bool> { throw Failure{}; };
    }
    co_return false;
  }
  const auto number = co_await visit(&answer, remaining);
  const auto nested = Traversal<std::unique_ptr<int>>::run(visit(&answer, remaining));
  const bool child = co_await visit(&unwind, remaining - 1, order, exceptional);
  EXPECT_EQ(*number, *nested);
  co_return child;
}

TEST(TraversalFrameDeathTest, CleanupDestroysTheDeepestLiveFrameFirst) {
  test::expectChildSuccess([&] {
    // A bounded process stack makes this expose recursive destruction on
    // systems with different default stack sizes.
    rlimit stack{};
    ASSERT_EQ(getrlimit(RLIMIT_STACK, &stack), 0);
    stack.rlim_cur = std::min(stack.rlim_cur, rlim_t{1024} * 1024);
    ASSERT_EQ(setrlimit(RLIMIT_STACK, &stack), 0);
    for (const bool exceptional : {false, true}) {
      for (const int depth : {32, 50'000}) {
        DestructionOrder order;
        try {
          EXPECT_FALSE(Traversal<bool>::run(visit(&unwind, depth, order, exceptional)));
          EXPECT_FALSE(exceptional);
        } catch (const Failure &) {
          EXPECT_TRUE(exceptional);
        }
        EXPECT_TRUE(order.ordered);
        EXPECT_EQ(order.next, depth + 1);
      }
    }
  });
}

} // namespace
} // namespace marble
