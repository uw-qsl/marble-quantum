// Inserted only into a memory test's child process (tests/bytes_in_use.py): the most bytes the process held in live
// blocks at once. Every allocation and every free goes through this library, which counts each live block at the
// allocator's usable size for it, so the peak is what the process asked for and had not freed, whatever the allocator
// keeps of freed blocks, gives back to the system or maps on its own: the peak resident size depends on that
// (glibc places a large block on the heap or maps it by a threshold it moves as blocks are freed), this does not.
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include <unistd.h>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#else
#include <malloc.h>
#endif

namespace {

// Signed: a block another allocator made (a malloc zone's on macOS) and freed here takes away bytes never added, the
// same at every run.
std::atomic<std::int64_t> inUse{0};
std::atomic<std::int64_t> peak{0};

std::int64_t usable(const void *block) {
#if defined(__APPLE__)
  return block == nullptr ? 0 : static_cast<std::int64_t>(malloc_size(block));
#else
  // glibc declares the block non-const, though it only reads the block's size.
  return static_cast<std::int64_t>(malloc_usable_size(const_cast<void *>(block))); // 0 for a null block
#endif
}

void added(const void *block) {
  if (block == nullptr) {
    return;
  }
  const std::int64_t size = usable(block);
  const std::int64_t now = inUse.fetch_add(size, std::memory_order_relaxed) + size;
  std::int64_t seen = peak.load(std::memory_order_relaxed);
  while (now > seen && !peak.compare_exchange_weak(seen, now, std::memory_order_relaxed)) {
  }
}

void removed(const void *block) { inUse.fetch_sub(usable(block), std::memory_order_relaxed); }

} // namespace

extern "C" {

// The most bytes in live blocks at once since the process began or since the last reset.
__attribute__((visibility("default"))) std::int64_t marble_peak_bytes_in_use() {
  return peak.load(std::memory_order_relaxed);
}

// Starts a new peak from the bytes in live blocks now.
__attribute__((visibility("default"))) void marble_reset_peak_bytes_in_use() {
  peak.store(inUse.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

} // extern "C"

#if defined(__APPLE__)

// The system's allocator, called by name from this library (dyld's interposing does not apply to the image that
// interposes), and the counted forms every other image's calls are bound to.
namespace {

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): this library is the allocator the process
// calls; each function hands its caller the block the system's allocator made, which the caller owns and frees.
void *countedMalloc(std::size_t size) {
  void *block = malloc(size);
  added(block);
  return block;
}

void *countedCalloc(std::size_t count, std::size_t size) {
  void *block = calloc(count, size);
  added(block);
  return block;
}

void *countedRealloc(void *block, std::size_t size) {
  const std::int64_t before = usable(block);
  void *moved = realloc(block, size);
  if (moved != nullptr || size == 0) { // a failed resize leaves the block as it was
    inUse.fetch_sub(before, std::memory_order_relaxed);
    added(moved);
  }
  return moved;
}

void countedFree(void *block) {
  removed(block);
  free(block);
}

int countedPosixMemalign(void **out, std::size_t alignment, std::size_t size) {
  const int failed = posix_memalign(out, alignment, size);
  if (failed == 0) {
    added(*out);
  }
  return failed;
}

void *countedAlignedAlloc(std::size_t alignment, std::size_t size) {
  void *block = aligned_alloc(alignment, size);
  added(block);
  return block;
}

void *countedValloc(std::size_t size) {
  void *block = valloc(size);
  added(block);
  return block;
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory)

struct Interposed {
  const void *replacement;
  const void *original;
};

} // namespace

#define MARBLE_INTERPOSE(replacement, original)                                                                        \
  __attribute__((used)) static const Interposed interposed_##original                                                  \
      __attribute__((section("__DATA,__interpose"))) = {reinterpret_cast<const void *>(&(replacement)),                \
                                                        reinterpret_cast<const void *>(&(original))}

MARBLE_INTERPOSE(countedMalloc, malloc);
MARBLE_INTERPOSE(countedCalloc, calloc);
MARBLE_INTERPOSE(countedRealloc, realloc);
MARBLE_INTERPOSE(countedFree, free);
MARBLE_INTERPOSE(countedPosixMemalign, posix_memalign);
MARBLE_INTERPOSE(countedAlignedAlloc, aligned_alloc);
MARBLE_INTERPOSE(countedValloc, valloc);

#else

// glibc's own entry points, which its malloc, calloc, realloc, free and memalign are: the definitions below take those
// names in the process (the library is preloaded) and call these.
extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier): glibc's own names for these entry points
void *__libc_malloc(std::size_t size);
void *__libc_calloc(std::size_t count, std::size_t size);
void *__libc_realloc(void *block, std::size_t size);
void __libc_free(void *block);
void *__libc_memalign(std::size_t alignment, std::size_t size);
// NOLINTEND(bugprone-reserved-identifier)

__attribute__((visibility("default"))) void *malloc(std::size_t size) {
  void *block = __libc_malloc(size);
  added(block);
  return block;
}

__attribute__((visibility("default"))) void *calloc(std::size_t count, std::size_t size) {
  void *block = __libc_calloc(count, size);
  added(block);
  return block;
}

__attribute__((visibility("default"))) void *realloc(void *block, std::size_t size) {
  const std::int64_t before = usable(block);
  void *moved = __libc_realloc(block, size);
  if (moved != nullptr || size == 0) { // a failed resize leaves the block as it was
    inUse.fetch_sub(before, std::memory_order_relaxed);
    added(moved);
  }
  return moved;
}

__attribute__((visibility("default"))) void free(void *block) {
  removed(block);
  __libc_free(block);
}

__attribute__((visibility("default"))) void *memalign(std::size_t alignment, std::size_t size) {
  void *block = __libc_memalign(alignment, size);
  added(block);
  return block;
}

__attribute__((visibility("default"))) void *aligned_alloc(std::size_t alignment, std::size_t size) {
  return memalign(alignment, size);
}

__attribute__((visibility("default"))) int posix_memalign(void **out, std::size_t alignment, std::size_t size) {
  void *block = memalign(alignment, size);
  if (block == nullptr) {
    return ENOMEM;
  }
  *out = block;
  return 0;
}

__attribute__((visibility("default"))) void *valloc(std::size_t size) {
  return memalign(static_cast<std::size_t>(sysconf(_SC_PAGESIZE)), size);
}

} // extern "C"

#endif
