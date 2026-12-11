#pragma once

// What the memory net reads of the process, each from the system it runs on: what the process may use, the memory it
// holds (what the system counts against it), and the part of that held in blocks its allocator has freed and keeps,
// where the system says so exactly. Internal to lib/Support.
//
// Example: on macOS a compilation allocates a 1 GB block, frees it and ends. The allocator keeps the block's pages for
// its next large block, so the process still holds them; but no live block starts in the block's region any more,
// which the allocator answers for each of its pages, so those bytes are freed memory still held, not memory in use.

#include <cstdint>
#include <string_view>

namespace marble {

// What the process may use: the least of the machine's memory, the container's limit and the address-space limit, in
// bytes; a phrase naming which it is, and one saying what raises it.
struct MemoryAllowance {
  std::uint64_t bytes = 0;
  std::string_view source;
  std::string_view raise;
};
MemoryAllowance memory_the_process_may_use();

// The memory the process holds now, as the system counts it against the process, in bytes (MemoryHeld.h).
std::uint64_t memory_the_process_holds();

// Of the memory the process holds, the bytes in blocks its allocator has freed and keeps for reuse, counted only where
// the system says exactly that they hold no live block: on macOS the large blocks the allocator keeps after they are
// freed, each a region of its own; 0 elsewhere (glibc's free chunks share pages with live ones, and its counts keep
// the chunks whose pages it gave back). Reading it walks the process's regions, so the net reads it only where the
// memory held alone reaches its limit.
std::uint64_t freed_memory_still_held();

// Asks the allocator to give the free memory it keeps back to the system, where it can: glibc's malloc_trim. macOS's
// allocator gives none back when asked, so there it does nothing.
void give_free_memory_back();

} // namespace marble
