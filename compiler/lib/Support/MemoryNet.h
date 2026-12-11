#pragma once

// The memory net's rules, applied at each of the watcher's readings (marble/Support/CompilationWatch.h), on one
// measure: the memory in use, which is the memory the process holds less what it holds in blocks the allocator has
// freed and keeps, counted only where the system says so exactly (ProcessMemory.h). Everything else the process holds
// counts as in use, the host's data and free memory the allocator cannot vouch for alike, so that every error is toward
// a located stop. Internal to lib/Support.
// - Stop: the memory in use reaches 90% of what the process may use (math::memory_net_limit). The compilation is asked
//   to stop, and stops at its next check with a located fault.
// - End: a compilation asked to stop that has not answered while the memory in use reaches the whole allowance ends
//   the process, since it is in a loop that never checks and the system would end the process without a word. Where
//   the memory in use was already past the whole when the stop was asked (memory the process held before, possible
//   only where the whole is not enforced at once, as the machine's memory with swap), the end comes once it has grown
//   by the net's margin, the whole less the net, past that: the process is never ended for what it held when asked.
//
// The memory held is read at every reading; the freed blocks, whose reading walks the process's regions, only where
// the memory held alone reaches the limit in question (the memory in use is never more), and then not at every
// reading: again once the memory held has gone half the way that was left to the whole allowance at the last such
// reading (past the whole, once it has grown by the net's margin), or once as many readings at the limit have gone by
// as had at the last one (the waits double). So a compilation that runs on at the limit for R readings has the freed
// blocks read about log2(R) + log2(allowance) times.
//
// Example: the process may use 1000 MB, the net is 900 MB. It holds 950 MB, 100 MB of them a large block an earlier
// compilation freed: 850 MB in use, below the net. A compilation that reuses that block stays at 950 MB held; the
// freed blocks are read again at readings 2, 4, 8, ... at the net, and once 900 MB are in use the stop is asked at the
// next of them.

#include <cstdint>

#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble {

class MemoryNet {
public:
  explicit MemoryNet(std::uint64_t mayUse);

  enum class Rule : std::uint8_t { none, stop, end };
  // What this reading calls for, where the process holds `holds` bytes: ask the compilation to stop, end the process,
  // or nothing. `freedStillHeld()` gives the bytes held in freed blocks, asked only on the schedule above; `answered`
  // says whether the compilation has answered a stop asked earlier.
  [[nodiscard]] Rule rule(std::uint64_t holds, llvm::function_ref<std::uint64_t()> freedStillHeld, bool answered);

  // The memory in use at the last reading that read the freed blocks: what decided a stop or an end.
  [[nodiscard]] std::uint64_t inUse() const { return inUse_; }
  // Whether the stop has been asked.
  [[nodiscard]] bool asked() const { return asked_; }

private:
  std::uint64_t mayUse_;
  std::uint64_t margin_; // the whole allowance less the net
  std::uint64_t limit_;  // the net, then, once the stop is asked, where the process ends
  bool asked_ = false;
  std::uint64_t inUse_ = 0;
  std::uint64_t readingsAtLimit_ = 0;  // the readings so far with the memory held at the limit
  std::uint64_t nextTimedReading_ = 1; // the count of such readings at which the freed blocks are read again
  std::uint64_t holdsMark_ = 0;        // the memory held at which they are read again
};

} // namespace marble
