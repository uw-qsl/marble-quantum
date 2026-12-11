// A separate binary so allocation accounting is confined to these traversals.
#include <cstddef>
#include <new>
#include <thread>

#include "TraversalAllocations.h"

#include <gtest/gtest.h>

#include "IsolatedTest.h"

#include "marble/math/TraversalFrame.h"

namespace {
thread_local const marble::test::AllocationCount *counted = nullptr;
constexpr auto kAllocationAlignment = std::align_val_t{alignof(std::max_align_t)};

void countAllocation(std::size_t bytes) noexcept {
  if (counted != nullptr) {
    ++counted->calls;
    if (bytes >= counted->messageLength && bytes < counted->messageLength + 64) {
      ++counted->messageCalls;
    }
  }
}
} // namespace

// Replace the entire default-aligned scalar family: a nothrow allocation can be freed by either ordinary delete
// or its sized form, and construction failure uses nothrow delete. Use the same aligned family for all of them
// so that forwarding never calls our own allocation functions again. The runtime owns the array and explicitly
// aligned families, including their nothrow and sized forms.
void *operator new(std::size_t bytes) {
  countAllocation(bytes);
  return ::operator new(bytes, kAllocationAlignment);
}

void *operator new(std::size_t bytes, const std::nothrow_t &tag) noexcept {
  countAllocation(bytes);
  return ::operator new(bytes, kAllocationAlignment, tag);
}

void operator delete(void *ptr) noexcept { ::operator delete(ptr, kAllocationAlignment); }
void operator delete(void *ptr, std::size_t) noexcept { ::operator delete(ptr, kAllocationAlignment); }
void operator delete(void *ptr, const std::nothrow_t &tag) noexcept {
  ::operator delete(ptr, kAllocationAlignment, tag);
}

namespace marble::test {
AllocationCount::AllocationCount(std::size_t length) : messageLength(length) { counted = this; }
AllocationCount::~AllocationCount() { counted = nullptr; }
} // namespace marble::test

namespace {
using Walk = marble::TraversalFrame<std::size_t, std::size_t>;

std::size_t allocations(std::size_t nodes, bool wide) {
  const marble::test::AllocationCount count;
  const auto visited = Walk::run(nodes, [wide](std::size_t remaining) -> Walk {
    std::size_t total = 1;
    if (wide) {
      for (std::size_t i = 1; i < remaining; ++i) {
        total += co_await std::size_t{1};
      }
    } else if (remaining > 1) {
      total += co_await (remaining - 1);
    }
    co_return total;
  });
  EXPECT_EQ(visited, nodes);
  return count.calls;
}

// The allocations of a thread's first walk: no block is kept from an earlier one.
std::size_t firstWalkAllocations(std::size_t nodes, bool wide) {
  std::size_t calls = 0;
  std::thread([&] { calls = allocations(nodes, wide); }).join();
  return calls;
}

TEST(TraversalAllocationDeathTest, AllocationsGrowSlowerThanTheNumberOfVisitedNodes) {
  marble::test::expectChildSuccess([] {
    for (const bool wide : {false, true}) {
      constexpr std::size_t nodes = 1024;
      const auto small = firstWalkAllocations(nodes, wide);
      const auto large = firstWalkAllocations(16 * nodes, wide);
      EXPECT_GT(small, 0U);
      EXPECT_LE(large, 3 * small) << "wide=" << wide;
    }
  });
}

// A compile starts a walk for each value it asks of a part, most of them a few frames deep: after the thread's first,
// such a walk allocates nothing.
TEST(TraversalAllocationDeathTest, AShallowWalkAfterTheThreadsFirstAllocatesNothing) {
  marble::test::expectChildSuccess([] {
    std::thread([] {
      EXPECT_GT(allocations(4, false), 0U); // the thread's first walk
      EXPECT_EQ(allocations(4, false), 0U);
      EXPECT_EQ(allocations(4, true), 0U);
      EXPECT_EQ(allocations(1, false), 0U);
    }).join();
  });
}
} // namespace
