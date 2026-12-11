#pragma once

#include <cstddef>

namespace marble::test {

// Counts allocations while this object is alive, in the traversal test binary.
// The allocation hook updates the counters through a pointer to const.
struct AllocationCount {
  explicit AllocationCount(std::size_t length = 0);
  AllocationCount(const AllocationCount &) = delete;
  AllocationCount &operator=(const AllocationCount &) = delete;
  ~AllocationCount();

  std::size_t messageLength;
  mutable std::size_t calls = 0;
  mutable std::size_t messageCalls = 0;
};

} // namespace marble::test
