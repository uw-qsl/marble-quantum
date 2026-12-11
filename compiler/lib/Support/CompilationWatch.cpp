#include "marble/Support/CompilationWatch.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <thread>

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include "MemoryNet.h"
#include "ProcessMemory.h"

namespace marble {
namespace {

// How often the waiting thread looks: short enough that Ctrl-C answers at once to a person, long enough that reading
// the memory the process holds costs little beside the compilation. It decides only when a compilation ends, never
// what it gives.
constexpr std::chrono::milliseconds kWatchInterval{20};

// The exit statuses of a process the watcher ends: 128 and the signal's number for an interrupt, as a shell reports a
// process SIGINT ended; failure for the memory.
constexpr int kInterruptedStatus = 130;

std::atomic<InterruptCheck> interruptCheck{nullptr};

// The test-only limits of a build with assertions (a release build has none, so no setting changes the net): what the
// process may use as a percentage of its memory in use when the compilation started (50: the whole below it), whether
// the compilation is to ignore the watcher's requests to stop (a stand-in for a loop that never checks, so that only
// the end of the process stops it); and how long a compilation waits before it signals that it is done (a stand-in for
// one that takes long to return once it has answered a stop: the watcher must leave the process to it).
struct TestLimits {
  std::optional<std::uint64_t> mayUsePercentOfStart;
  bool compilationIgnoresStops = false;
  std::chrono::milliseconds returnsAfter{0};
};
TestLimits testLimits() {
  TestLimits out;
#ifndef NDEBUG
  std::uint64_t number = 0;
  if (const char *percent = std::getenv("MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START");
      percent != nullptr && !llvm::StringRef(percent).getAsInteger(10, number)) {
    out.mayUsePercentOfStart = number;
  }
  out.compilationIgnoresStops = std::getenv("MARBLE_TEST_COMPILATION_IGNORES_STOPS") != nullptr;
  if (const char *wait = std::getenv("MARBLE_TEST_COMPILATION_RETURNS_AFTER_MILLISECONDS");
      wait != nullptr && !llvm::StringRef(wait).getAsInteger(10, number)) {
    out.returnsAfter = std::chrono::milliseconds(number);
  }
#endif
  return out;
}

[[noreturn]] void endTheProcess(math::CompilationStop::Reason reason, const math::MemoryReading &memory) {
  llvm::errs() << "error: MARBLE: " << math::compilation_stop_text(reason, memory, "")
               << " The compilation did not reach a point where it could stop, so the process ends here.\n";
  llvm::errs().flush();
  // _Exit, not exit: the compilation's thread still runs, and the static destructors exit would run are its data
  std::_Exit(reason == math::CompilationStop::Reason::interrupt ? kInterruptedStatus : EXIT_FAILURE);
}

} // namespace

void set_interrupt_check(InterruptCheck check) { interruptCheck.store(check); }

void CompilationDone::signal() {
  std::this_thread::sleep_for(testLimits().returnsAfter); // none outside a test of a build with assertions
  {
    const std::scoped_lock lock(mutex_);
    done_ = true;
  }
  signalled_.notify_one();
}

bool CompilationDone::watch(math::CompilationStop &stop) {
  using Reason = math::CompilationStop::Reason;
  const TestLimits test = testLimits();
  math::MemoryReading memory{.atStart = memory_the_process_holds()};
  const MemoryAllowance allowance = memory_the_process_may_use();
  memory.mayUse = allowance.bytes;
  memory.mayUseSource = allowance.source;
  memory.raise = allowance.raise;
  if (test.mayUsePercentOfStart) { // of the memory in use at the start, the net's own measure
    memory.mayUse =
        (memory.atStart - std::min(memory.atStart, freed_memory_still_held())) / 100 * *test.mayUsePercentOfStart;
    memory.mayUseSource = "the test's limit, MARBLE_TEST_MEMORY_MAY_USE_PERCENT_OF_START";
    memory.raise = "raise the test's limit";
  }
  MemoryNet net(memory.mayUse);
  unsigned interrupts = 0;
  std::unique_lock lock(mutex_);
  while (!signalled_.wait_for(lock, kWatchInterval, [&] { return done_; })) {
    lock.unlock();
    memory.now = memory_the_process_holds(); // 0 where the system gives no reading: the net then never fires
    const InterruptCheck check = interruptCheck.load();
    if (check != nullptr && check()) {
      if (++interrupts >= 2) {
        endTheProcess(Reason::interrupt, memory);
      }
      if (!test.compilationIgnoresStops) {
        stop.request(Reason::interrupt, memory);
      }
    }
    const MemoryNet::Rule rule =
        memory.now == 0 ? MemoryNet::Rule::none : net.rule(memory.now, freed_memory_still_held, stop.answered());
    memory.inUse = net.inUse();
    if (rule == MemoryNet::Rule::end) {
      endTheProcess(Reason::memory, memory);
    }
    if (rule == MemoryNet::Rule::stop && !test.compilationIgnoresStops) {
      stop.request(Reason::memory, memory);
    }
    lock.lock();
  }
  return net.asked();
}

} // namespace marble
