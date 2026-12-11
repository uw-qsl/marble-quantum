#include "marble/Support/DeepNesting.h"

#include <algorithm>
#include <cassert>
#include <format>
#include <limits>

#include <pthread.h>

#include "mlir/IR/Operation.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Errno.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "ProcessMemory.h"
#include "marble/Support/CompilationWatch.h"
#include "marble/math/BudgetMessages.h"
#include "marble/math/CompilationStop.h"
#include "marble/math/Error.h"
#include "marble/math/ThreadCaches.h"

namespace marble {
namespace {

// The stack every compilation ran on before it had a thread of its own: the main thread's, 8 MiB by default on macOS
// and on Linux. The work at no nesting needs no more.
constexpr std::uint64_t kStackAtNoNesting = std::uint64_t{8} << 20U;
// The room for one level of nesting. MLIR's deepest recursion, its parser's, holds about ten frames per region (the
// region, its block, the operation, the operation's own parser and their helpers), about 2 KiB in an optimized build
// (an 8 MiB stack reads near 3,800 nested sums); a level gets eight times that, room for an unoptimized or a sanitized
// build. The system commits only the pages a run touches, so the room is reserved, not used.
constexpr std::uint64_t kStackPerNestingLevel = std::uint64_t{16} << 10U;

// What a compilation's thread is given: its work, the caller's budget message spelling, the request to stop it that
// its meter answers to, and the completion it signals to the thread that waits for it (Support/CompilationWatch.h).
struct ThreadWork {
  llvm::function_ref<void()> work;
  bool pythonBudgetMessages;
  math::CompilationStop stop;
  CompilationDone done;
};

// The thread's entry: the work it was given, run to its end. The number caches the work made on this thread are freed
// when it ends, however it ends: only this thread can free them (math/ThreadCaches.h).
void *runWork(void *given) {
  ThreadWork &thread = *static_cast<ThreadWork *>(given);
  {
    const llvm::scope_exit released([] {
      math::set_compilation_stop_of_this_thread(nullptr);
      math::release_number_caches_of_this_thread();
    });
    math::set_compilation_stop_of_this_thread(&thread.stop);
    math::use_python_budget_messages(thread.pythonBudgetMessages);
    thread.work();
  }
  thread.done.signal();
  return nullptr;
}

} // namespace

TextNesting nestingOf(std::string_view text) {
  TextNesting out;
  std::uint64_t open = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    switch (text[i]) {
    case '"': // a string literal, to its closing quote; a backslash escapes the character after it
      for (++i; i < text.size() && text[i] != '"'; ++i) {
        i += text[i] == '\\' ? 1 : 0;
      }
      break;
    case '/': // a comment, to the end of its line
      if (i + 1 < text.size() && text[i + 1] == '/') {
        i = std::min(text.find('\n', i), text.size());
      }
      break;
    case '{':
    case '[':
    case '(':
    case '<':
      if (++open > out.depth) {
        out = {.depth = open, .deepestOffset = i};
      }
      break;
    case '>':
      if ((i > 0 && text[i - 1] == '-') || (i + 1 < text.size() && text[i + 1] == '=')) { // the arrow, or >=
        break;
      }
      [[fallthrough]];
    case '}':
    case ']':
    case ')':
      open -= open != 0 ? 1 : 0;
      break;
    default:
      break;
    }
  }
  return out;
}

std::uint64_t stackForNesting(std::uint64_t depth) {
  constexpr std::uint64_t kLargest = std::numeric_limits<std::uint64_t>::max();
  if (depth > (kLargest - kStackAtNoNesting) / kStackPerNestingLevel) {
    return kLargest;
  }
  return kStackAtNoNesting + (depth * kStackPerNestingLevel);
}

std::expected<void, std::string> runOnThreadWithStack(std::uint64_t bytes, llvm::function_ref<void()> work) {
  // By hand, not llvm::thread (nor llvm::runOnNewStack, which uses it): llvm::thread ends the process where the system
  // refuses the thread (ReportErrnumFatal), and a refused stack must be a message.
  const std::uint64_t page = llvm::sys::Process::getPageSizeEstimate(); // macOS takes only whole pages
  if (bytes > std::numeric_limits<std::size_t>::max() - page) {
    return std::unexpected(std::format("a stack of {} bytes is past the addresses a process has", bytes));
  }
  const auto size = static_cast<std::size_t>((bytes + page - 1) / page * page);
  pthread_attr_t attributes;
  if (const int error = pthread_attr_init(&attributes); error != 0) {
    return std::unexpected(llvm::sys::StrError(error));
  }
  const llvm::scope_exit destroyed([&] { pthread_attr_destroy(&attributes); });
  if (const int error = pthread_attr_setstacksize(&attributes, size); error != 0) {
    return std::unexpected(llvm::sys::StrError(error));
  }
  ThreadWork given{
      .work = work, .pythonBudgetMessages = math::python_budget_messages_enabled(), .stop = {}, .done = {}};
  pthread_t thread;
  if (const int error = pthread_create(&thread, &attributes, runWork, &given); error != 0) {
    return std::unexpected(llvm::sys::StrError(error));
  }
  const bool stoppedForMemory = given.done.watch(given.stop); // Ctrl-C and the memory net, until the work is done
  // A thread this one created, joinable and not itself, is joined (EDEADLK, EINVAL and ESRCH cannot apply).
  [[maybe_unused]] const int joined = pthread_join(thread, nullptr);
  assert(joined == 0 && "a thread created here is joined");
  if (stoppedForMemory) {
    // The thread is gone, and with it every block it held (its allocator's caches included): the one place the
    // allocator is asked to give free memory back, after a compilation the memory net stopped.
    give_free_memory_back();
  }
  return {};
}

std::string stackRefusal(std::string_view text, llvm::StringRef bufferName, TextNesting nesting, std::uint64_t bytes,
                         std::string_view reason) {
  llvm::SourceMgr sources;
  const llvm::StringRef buffer(text.data(), text.size());
  sources.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(buffer, bufferName, /*RequiresNullTerminator=*/false),
                             llvm::SMLoc());
  const llvm::SMLoc at =
      text.empty() ? llvm::SMLoc() : llvm::SMLoc::getFromPointer(text.data() + nesting.deepestOffset);
  const std::string message =
      std::format("the program nests {} levels deep here; MLIR reads, checks, prints and frees it by calling itself "
                  "once a level, which needs a thread with a stack of {} bytes, and the system will not give one "
                  "({}). Run it where a process may reserve that much memory, or nest the program less deeply",
                  nesting.depth, bytes, reason) +
      math::refusal_text("compiler.stack", "stack", bytes, 0);
  std::string out;
  llvm::raw_string_ostream os(out);
  sources.PrintMessage(os, at, llvm::SourceMgr::DK_Error, message);
  return out;
}

std::expected<void, std::string> runOnStackForNesting(std::string_view text, llvm::StringRef bufferName,
                                                      llvm::function_ref<void()> work) {
  const TextNesting nesting = nestingOf(text);
  const std::uint64_t bytes = stackForNesting(nesting.depth);
  std::expected<void, std::string> ran = runOnThreadWithStack(bytes, work);
  if (!ran.has_value()) {
    return std::unexpected(stackRefusal(text, bufferName, nesting, bytes, ran.error()));
  }
  return {};
}

void eraseNestedOperations(mlir::Operation *root) {
  // Each operation nested in root, after the operation it is nested in (a walk on an explicit stack); read backwards,
  // each comes before the one it is nested in.
  llvm::SmallVector<mlir::Operation *> nested;
  llvm::SmallVector<mlir::Operation *> work = {root};
  while (!work.empty()) {
    mlir::Operation *op = work.pop_back_val();
    if (op != root) {
      nested.push_back(op);
    }
    for (mlir::Region &region : op->getRegions()) {
      for (mlir::Block &block : region) {
        for (mlir::Operation &inner : block) {
          work.push_back(&inner);
        }
      }
    }
  }
  for (mlir::Operation *op : nested) { // no use is left for an erasure to find
    for (mlir::OpOperand &operand : op->getOpOperands()) {
      operand.drop();
    }
    for (mlir::BlockOperand &successor : op->getBlockOperands()) {
      successor.drop();
    }
  }
  for (mlir::Operation *op : llvm::reverse(nested)) { // its regions already emptied
    op->erase();
  }
}

} // namespace marble
