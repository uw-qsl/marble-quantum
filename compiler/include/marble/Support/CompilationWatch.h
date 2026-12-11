#pragma once

// The watcher of a compilation. The thread that waits for a compilation's own thread (runOnThreadWithStack) wakes at a
// short fixed interval and asks two things: whether an interrupt arrived (through the check a host sets), and what the
// memory net's rules call for (lib/Support/MemoryNet.h): the memory in use, which is what the process holds less the
// large blocks its allocator has freed and keeps where the system says so exactly, at 90% of what the process may use.
// Either asks the compilation to stop, and it stops at its next check with a located fault. A second interrupt, or the
// memory in use at the whole allowance while a compilation asked by the net has not answered, ends the process. No
// result depends on the interval.

#include <condition_variable>
#include <mutex>

#include "marble/math/CompilationStop.h"

namespace marble {

// Whether an interrupt arrived since the last call, asked on the waiting thread: a host that receives interrupts for
// the compilation sets it once (the Python bindings, at import). None set: no interrupt is looked for.
using InterruptCheck = bool (*)();
void set_interrupt_check(InterruptCheck check);

// The compilation's completion, which its thread signals and the waiting thread watches for.
class CompilationDone {
public:
  void signal();
  // Waits until signalled, watching meanwhile: at each interval, an interrupt or the memory net asks `stop` to end the
  // compilation; a second interrupt ends the process, and so does the memory net where the compilation it asked has run
  // on without answering. Returns whether the memory net asked the compilation to stop.
  [[nodiscard]] bool watch(math::CompilationStop &stop);

private:
  std::mutex mutex_;
  std::condition_variable signalled_;
  bool done_ = false;
};

} // namespace marble
