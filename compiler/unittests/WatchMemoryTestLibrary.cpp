// Inserted only into tests/test_memory_net.py's child process: a fixed reading of RLIMIT_AS, the address space left as
// it is; and an allocation for the next compilation's thread, as one block or as many blocks of a given size, of which
// a given part is touched: made and touched before the thread is created (so it is in place at the watcher's first
// reading, however slowly the system gives pages) and freed by the thread after its work. Where asked, the reading of
// RLIMIT_AS is fixed where the allocation is placed, from what the process holds then (the memory net's own reading),
// so that the process holds a given share of what it may use as its compilation starts.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

#if !defined(__APPLE__)
#include <dlfcn.h>
#endif

#include "Support/MemoryHeld.h" // the memory net's own reading, which allocates nothing and links nothing

namespace {
std::atomic<rlim_t> allowance{RLIM_INFINITY};
std::atomic<std::size_t> nextWorkerAllocation{0};
std::atomic<std::size_t> nextWorkerResident{0};
std::atomic<std::size_t> nextWorkerBlock{0};
std::atomic<std::uint64_t> nextWorkerHeldPercent{0};

void touchPages(void *pages, std::size_t bytes) {
  // A volatile write per page is needed to give the pages a physical footprint.
  auto *touched = static_cast<volatile unsigned char *>(pages);
  const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  for (std::size_t offset = 0; offset < bytes; offset += page) {
    touched[offset] = 1;
  }
  if (bytes != 0) {
    touched[bytes - 1] = 1; // the last page, which the stride may pass over
  }
}

int fixedAllowance(int resource, rlimit *limits) {
  const rlim_t fixed = allowance.load(std::memory_order_relaxed);
  if (resource != RLIMIT_AS || fixed == RLIM_INFINITY) {
    return -1;
  }
  *limits = {.rlim_cur = fixed, .rlim_max = RLIM_INFINITY};
  return 0;
}

using WorkerEntry = void *(*)(void *);

// Real allocations of the native heap, `allocation` bytes in blocks of `block` (one block where it is 0), of which the
// first `resident` bytes are touched and so held; freed when the holder ends.
class Allocations {
public:
  Allocations(std::size_t allocation, std::size_t resident, std::size_t block)
      : block_(block == 0 ? allocation : block) {
    std::size_t touched = 0;
    for (std::size_t made = 0; block_ != 0 && made + block_ <= allocation; made += block_) {
      unsigned char *pages = allocator_.allocate(block_);
      blocks_.push_back(pages);
      const std::size_t touch = std::min(block_, resident - std::min(resident, touched));
      touchPages(pages, touch);
      touched += touch;
    }
  }
  ~Allocations() {
    for (unsigned char *pages : blocks_) {
      allocator_.deallocate(pages, block_);
    }
  }
  Allocations(const Allocations &) = delete;
  Allocations &operator=(const Allocations &) = delete;
  Allocations(Allocations &&) = delete;
  Allocations &operator=(Allocations &&) = delete;

private:
  std::size_t block_;
  std::allocator<unsigned char> allocator_;
  std::vector<unsigned char *> blocks_;
};

struct Worker {
  WorkerEntry entry;
  void *argument;
  std::unique_ptr<Allocations> held;
};

void *runWithAllocation(void *argument) {
  const std::unique_ptr<Worker> worker(static_cast<Worker *>(argument));
  return worker->entry(worker->argument); // the allocations are freed as `worker` is, after the work
}

int startWorker(decltype(&pthread_create) original, pthread_t *thread, const pthread_attr_t *attributes,
                WorkerEntry entry, void *argument) {
  const std::size_t allocation = nextWorkerAllocation.exchange(0, std::memory_order_acquire);
  if (allocation == 0) {
    return original(thread, attributes, entry, argument);
  }
  std::unique_ptr<Worker> worker(new (std::nothrow) Worker{
      .entry = entry,
      .argument = argument,
      .held = std::make_unique<Allocations>(allocation, nextWorkerResident.load(std::memory_order_relaxed),
                                            nextWorkerBlock.load(std::memory_order_relaxed))});
  if (worker == nullptr) {
    return ENOMEM;
  }
  if (const std::uint64_t percent = nextWorkerHeldPercent.exchange(0, std::memory_order_relaxed); percent != 0) {
    // where the allocation is placed: what the process may use, so that it holds `percent` of it now
    allowance.store(static_cast<rlim_t>(marble::memory_held_by_the_process() / percent * 100),
                    std::memory_order_relaxed);
  }
  Worker *const given = worker.release();
  const int error = original(thread, attributes, runWithAllocation, given);
  if (error != 0) {
    worker.reset(given);
  }
  return error;
}
} // namespace

extern "C" {
void marble_watch_allow_memory(rlim_t bytes) { allowance.store(bytes, std::memory_order_relaxed); }
// `heldPercent`: 0 leaves the allowance as it is; else it is fixed where the allocation is placed, so that the process
// holds that share of it then.
void marble_watch_allocate_on_worker(std::size_t allocation, std::size_t resident, std::size_t block,
                                     std::uint64_t heldPercent) {
  nextWorkerResident.store(resident, std::memory_order_relaxed);
  nextWorkerBlock.store(block, std::memory_order_relaxed);
  nextWorkerHeldPercent.store(heldPercent, std::memory_order_relaxed);
  nextWorkerAllocation.store(allocation, std::memory_order_release);
}
// The reading of RLIMIT_AS as fixed now (RLIM_INFINITY where none is).
rlim_t marble_watch_allowance() { return allowance.load(std::memory_order_relaxed); }
}

#if defined(__APPLE__)
namespace {
int watchedGetrlimit(int resource, rlimit *limits) {
  if (fixedAllowance(resource, limits) == 0) {
    return 0;
  }
  return getrlimit(resource, limits);
}

int watchedPthreadCreate(pthread_t *thread, const pthread_attr_t *attributes, WorkerEntry entry, void *argument) {
  return startWorker(pthread_create, thread, attributes, entry, argument);
}

// dyld replaces calls from other images and leaves the original calls from this image alone.
[[gnu::used, gnu::section("__DATA,__interpose")]] const struct {
  decltype(&getrlimit) replacement;
  decltype(&getrlimit) original;
} allowanceInterposition{.replacement = watchedGetrlimit, .original = getrlimit};
[[gnu::used, gnu::section("__DATA,__interpose")]] const struct {
  decltype(&pthread_create) replacement;
  decltype(&pthread_create) original;
} workerInterposition{.replacement = watchedPthreadCreate, .original = pthread_create};
} // namespace
#else
extern "C" int getrlimit(__rlimit_resource_t resource, rlimit *limits) noexcept {
  if (fixedAllowance(resource, limits) == 0) {
    return 0;
  }
  static const auto original = reinterpret_cast<decltype(&getrlimit)>(dlsym(RTLD_NEXT, "getrlimit"));
  return original(resource, limits);
}

extern "C" int pthread_create(pthread_t *thread, const pthread_attr_t *attributes, WorkerEntry entry,
                              void *argument) noexcept {
  static const auto original = reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
  return startWorker(original, thread, attributes, entry, argument);
}
#endif
