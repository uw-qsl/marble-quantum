// A library for the tests that need the system to refuse a large mapping (tests/test_deep_native_compile.py: a thread's
// stack sized for a million levels of nesting). Loaded into a process before its own work (DYLD_INSERT_LIBRARIES on
// macOS, LD_PRELOAD on Linux, ctypes in a Python process), it reserves the process's free addresses with no access, the
// largest ranges first, until no free range of MARBLE_ADDRESS_SPACE_LEFT bytes is left; any larger mapping is then
// refused, on every platform. A limit on the process's address space (setrlimit's RLIMIT_AS) does the same on Linux
// only: macOS refuses to set one. Without the variable it reserves nothing.

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

// Every free range of at least `left` bytes reserved, from the largest a mapping can be down to `left`: after it no
// mapping of `left` bytes or more can be made. Each size is mapped until the system refuses it, so a range is reserved
// in at most one piece of each size.
void reserveAddressSpace(std::uint64_t left) {
  for (unsigned bits = 62; bits > 0 && (std::uint64_t{1} << bits) >= left; --bits) {
    const auto size = static_cast<std::size_t>(std::uint64_t{1} << bits);
    for (const void *range = nullptr; range != MAP_FAILED;) {
      range = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    }
  }
}

// Run when the library is loaded, before the process's own code where it is inserted.
[[gnu::constructor, gnu::used]] void reserveAsTheEnvironmentAsks() {
  const char *left = std::getenv("MARBLE_ADDRESS_SPACE_LEFT"); // NOLINT(concurrency-mt-unsafe): read before any thread
  if (left != nullptr) {
    reserveAddressSpace(std::strtoull(left, nullptr, 10));
  }
}

} // namespace
