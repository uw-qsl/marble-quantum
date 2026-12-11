// The request that a compilation end from outside it (CompilationStop.h), and the text of its fault.

#include "marble/math/CompilationStop.h"

#include <format>

#include "marble/math/Error.h"

namespace marble::math {
namespace {

thread_local CompilationStop *stopOfThisThread = nullptr;

// What the process held and may use, as the fault states it; for the memory net, also what it counted in use.
std::string memoryText(const MemoryReading &memory, bool withUse) {
  std::string inUse;
  if (withUse) {
    inUse = memory.inUse < memory.now ? std::format(", {} of them in use (the rest held in blocks the allocator has "
                                                    "freed and keeps for reuse)",
                                                    memory.inUse)
                                      : std::string(", all of them in use");
  }
  return std::format("The process held {} bytes when the compilation started and {} bytes now{}; it may use {} bytes "
                     "({}), and the memory net stops a compilation where the memory in use reaches {}% of that, {} "
                     "bytes.",
                     memory.atStart, memory.now, inUse, memory.mayUse, memory.mayUseSource, kMemoryNetPercent,
                     memory_net_limit(memory.mayUse));
}

} // namespace

void CompilationStop::request(Reason reason, const MemoryReading &memory) {
  if (requested()) {
    return;
  }
  memory_ = memory;
  reason_.store(reason, std::memory_order_release);
}

Error CompilationStop::answerWithFault(std::string_view where, std::uint64_t steps) {
  answered_.store(true, std::memory_order_release);
  const Reason reason = reason_.load(std::memory_order_acquire);
  return Error{.code = ErrorCode::internal,
               .outside_stop = reason == Reason::interrupt ? OutsideStop::interrupt : OutsideStop::memory,
               .message = compilation_stop_text(reason, memory_,
                                                std::format("{}, after {} steps of compilation_steps", where, steps))};
}

std::string compilation_stop_text(CompilationStop::Reason reason, const MemoryReading &memory, std::string_view place) {
  if (reason == CompilationStop::Reason::interrupt) {
    return std::format("the compilation was interrupted (Ctrl-C){}. No result is given, and nothing of the "
                       "compilation is kept: compile the program again for its result. {}",
                       place, memoryText(memory, false));
  }
  return std::format("the compilation was stopped by the memory net{}: a fault of this run, not a result (no part "
                     "of it is kept, nothing is cut or left unknown). {} To compile the program, free memory your "
                     "session holds (or compile in a fresh process) or {}: the same program then compiles to the same "
                     "result. Otherwise, report the program.",
                     place, memoryText(memory, true), memory.raise);
}

void set_compilation_stop_of_this_thread(CompilationStop *stop) { stopOfThisThread = stop; }

CompilationStop *compilation_stop_of_this_thread() { return stopOfThisThread; }

} // namespace marble::math
