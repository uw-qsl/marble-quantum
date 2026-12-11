#pragma once

// A request from outside a compilation that it end: Ctrl-C, or the memory net (the memory in use at 90% of what the
// process may use). The thread that waits for the compilation (compiler Support/CompilationWatch.h) makes the request;
// the compilation's own thread finds it at its meter's next charge (Metered.h) and ends there with a located fault,
// through the path every fault takes: never a result, so no cut, no dropped attempt and no unknown. When the watcher
// looks decides only when a compilation ends, never what it gives.
//
// Example: Ctrl-C while selection prices a piece ends the compilation within that construction's next charges, with a
// message naming selection, the construction, the target size, the steps so far and the process's memory.

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

namespace marble::math {

struct Error;

// What the watcher read of the process's memory, in bytes: what the process held at the compilation's start and now,
// how much of it the memory net counted in use at its last reading (what the process holds less the blocks its
// allocator has freed and keeps, where the system says so; 0 where the net has not read it), and what the process may
// use (the least of the machine's memory, the container's limit and the address-space limit), with which that was and
// what raises it.
struct MemoryReading {
  std::uint64_t atStart = 0;
  std::uint64_t now = 0;
  std::uint64_t inUse = 0;
  std::uint64_t mayUse = 0;
  std::string_view mayUseSource; // a phrase naming the limit, static text
  std::string_view raise; // a phrase saying what raises the limit ("use a machine with more memory"), static text
};

// The part of what the process may use at which the memory net stops a compilation: 90%.
inline constexpr std::uint64_t kMemoryNetPercent = 90;
// `mayUse` bytes' kMemoryNetPercent, exact for every 64-bit count.
constexpr std::uint64_t memory_net_limit(std::uint64_t mayUse) {
  return (mayUse / 100 * kMemoryNetPercent) + (mayUse % 100 * kMemoryNetPercent / 100);
}

class CompilationStop {
public:
  enum class Reason : std::uint8_t { none, interrupt, memory };

  // The watcher's request, from the one thread that watches; the first reason stays.
  void request(Reason reason, const MemoryReading &memory);
  // Whether a stop is requested: read where the meter settles on the compilation's thread.
  [[nodiscard]] bool requested() const { return reason_.load(std::memory_order_acquire) != Reason::none; }
  // Answers the stop, once requested, and gives the fault the compilation ends with: `where`, the meter's site
  // (" during selection (`diagonal`) at target N = 4"), and `steps`, the compilation's steps so far. From here the
  // compilation charges no more work, it only returns, and the watcher sees answered().
  [[nodiscard]] Error answerWithFault(std::string_view where, std::uint64_t steps);
  // Whether the compilation has taken its fault: read by the watcher, which then leaves the process alone.
  [[nodiscard]] bool answered() const { return answered_.load(std::memory_order_acquire); }

private:
  std::atomic<Reason> reason_{Reason::none};
  std::atomic<bool> answered_{false};
  MemoryReading memory_; // written before reason_ is, read after it is seen
};

// The text of a stop for `reason` with the process's memory and what to do; `place` is where the compilation was and
// its steps (" during selection, after 12 steps of compilation_steps"), or empty where the watcher ends the process
// before the compilation reached a point where it could say.
std::string compilation_stop_text(CompilationStop::Reason reason, const MemoryReading &memory, std::string_view place);

// The stop request the compilation running on this thread answers to, or none (a compilation not run by a watcher).
void set_compilation_stop_of_this_thread(CompilationStop *stop);
[[nodiscard]] CompilationStop *compilation_stop_of_this_thread();

} // namespace marble::math
