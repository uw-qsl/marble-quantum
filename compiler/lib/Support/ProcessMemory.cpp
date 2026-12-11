// What the memory net reads of the process (ProcessMemory.h), on macOS and on Linux.

#include "ProcessMemory.h"

#include "MemoryHeld.h"

#include <charconv>
#include <limits>
#include <optional>

#include <sys/resource.h>
#include <unistd.h>

#include "llvm/ADT/StringRef.h"

#if defined(__APPLE__)
#include <algorithm>
#include <bit>

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <malloc/malloc.h>
#else
#include <memory>
#include <string>

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"

#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace marble {
namespace {

#if !defined(__APPLE__)
// The decimal number at the start of `text`, after spaces, or none.
std::optional<std::uint64_t> leadingNumber(llvm::StringRef text) {
  text = text.ltrim();
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.begin(), text.end(), value);
  if (error != std::errc() || end == text.begin()) {
    return std::nullopt;
  }
  return value;
}

// The whole contents of a file the system makes as it is read (/proc, /sys), or none.
std::optional<std::string> fileText(const char *path) {
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer = llvm::MemoryBuffer::getFileAsStream(path);
  if (!buffer) {
    return std::nullopt;
  }
  return (*buffer)->getBuffer().str();
}

// The container's limit: memory.max of the process's cgroup (version 2, "0::/path" in /proc/self/cgroup), or of the
// root of the cgroup file system as a container mounts it; none where it says "max" or there is none.
std::optional<std::uint64_t> containerLimit() {
  std::string path = "/sys/fs/cgroup/memory.max";
  if (const std::optional<std::string> groups = fileText("/proc/self/cgroup")) {
    for (llvm::StringRef line : llvm::split(*groups, '\n')) {
      if (line.consume_front("0::")) {
        path = "/sys/fs/cgroup" + line.rtrim().str() + "/memory.max";
      }
    }
  }
  for (const std::string &candidate : {path, std::string("/sys/fs/cgroup/memory.max")}) {
    if (const std::optional<std::string> text = fileText(candidate.c_str())) {
      return leadingNumber(*text); // "max": none
    }
  }
  return std::nullopt;
}
#endif

#if defined(__APPLE__)
// Whether the system tags a region as holding the allocator's large blocks (mach/vm_statistics.h): each such block is
// a region of its own, live or kept by the allocator for reuse once freed.
bool holdsLargeBlocks(unsigned tag) {
  return tag == VM_MEMORY_MALLOC_LARGE || tag == VM_MEMORY_MALLOC_LARGE_REUSABLE ||
         tag == VM_MEMORY_MALLOC_LARGE_REUSED || tag == VM_MEMORY_MALLOC_HUGE;
}

// The end of the last live block that starts in [from, to), or 0 where none does: malloc_size answers a live block's
// size at its start and 0 at any other address, a freed block's included, so the pages are asked one by one and each
// live block found is passed over. A large block starts at a page of its first region (a block past the system's
// largest region continues in the next ones), so a region of live blocks answers at its first page, and only a region
// of freed blocks is asked at every page.
mach_vm_address_t endOfLiveBlocks(mach_vm_address_t from, mach_vm_address_t to) {
  mach_vm_address_t end = 0;
  for (mach_vm_address_t page = from; page < to;) {
    const std::size_t live = malloc_size(std::bit_cast<const void *>(page));
    if (live == 0) {
      page += vm_page_size;
      continue;
    }
    end = page + ((live + vm_page_size - 1) / vm_page_size * vm_page_size);
    page = end;
  }
  return end;
}

// The bytes of a region the footprint counts: its resident pages less the reusable ones (resident, but given back to
// the system), and its pages in the compressor or swapped out (the footprint counts compressed memory: an idle freed
// block is soon compressed); none where the system will not say.
std::uint64_t countedBytes(mach_vm_address_t address) {
  mach_vm_size_t size = 0;
  natural_t depth = 0;
  vm_region_submap_info_data_64_t pages{};
  mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
  // the system's call takes its info as an array of integers
  if (mach_vm_region_recurse(mach_task_self(), &address, &size, &depth,
                             reinterpret_cast<vm_region_recurse_info_t>(&pages), &count) != KERN_SUCCESS ||
      pages.pages_resident < pages.pages_reusable) {
    return 0;
  }
  const std::uint64_t residentPages = pages.pages_resident - pages.pages_reusable;
  return (residentPages + pages.pages_swapped_out) * vm_page_size;
}
#endif

} // namespace

MemoryAllowance memory_the_process_may_use() {
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long pageSize = sysconf(_SC_PAGESIZE);
  MemoryAllowance out{.bytes = pages > 0 && pageSize > 0
                                   ? static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(pageSize)
                                   : std::numeric_limits<std::uint64_t>::max(), // unknown: no limit from it
                      .source = "the machine's memory",
                      .raise = "use a machine with more memory"};
#if !defined(__APPLE__)
  if (const std::optional<std::uint64_t> container = containerLimit(); container && *container < out.bytes) {
    out = {.bytes = *container,
           .source = "the container's limit, cgroup memory.max",
           .raise = "raise the container's limit (memory.max)"};
  }
#endif
  rlimit addresses{};
  if (getrlimit(RLIMIT_AS, &addresses) == 0 && addresses.rlim_cur != RLIM_INFINITY &&
      static_cast<std::uint64_t>(addresses.rlim_cur) < out.bytes) {
    out = {.bytes = static_cast<std::uint64_t>(addresses.rlim_cur),
           .source = "the address-space limit, RLIMIT_AS",
           .raise = "raise the address-space limit (ulimit -v)"};
  }
  return out;
}

std::uint64_t memory_the_process_holds() { return memory_held_by_the_process(); }

std::uint64_t freed_memory_still_held() {
#if defined(__APPLE__)
  std::uint64_t bytes = 0;
  mach_vm_address_t liveUntil = 0; // the end of the last live large block found: the regions below it are its pages
  // One region a step of the task's own map, in address order (the allocator's regions are never inside a submap, the
  // shared region's): the short reading gives the tag, and a region of freed large blocks is read again for its pages.
  // A region that starts inside a live block, or where one starts, counts whole as in use.
  for (mach_vm_address_t address = 0;;) {
    mach_vm_size_t size = 0;
    natural_t depth = 0;
    vm_region_submap_short_info_data_64_t tagged{};
    mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
    // the system's call takes its info as an array of integers
    if (mach_vm_region_recurse(mach_task_self(), &address, &size, &depth,
                               reinterpret_cast<vm_region_recurse_info_t>(&tagged), &count) != KERN_SUCCESS) {
      return bytes; // no region past `address`
    }
    if (tagged.is_submap == 0 && holdsLargeBlocks(tagged.user_tag)) {
      const mach_vm_address_t end = address + size;
      const bool insideALiveBlock = address < liveUntil;
      const mach_vm_address_t from = std::max(address, liveUntil);
      const mach_vm_address_t liveEnd = from < end ? endOfLiveBlocks(from, end) : 0;
      liveUntil = std::max(liveUntil, liveEnd);
      if (!insideALiveBlock && liveEnd == 0) {
        bytes += countedBytes(address);
      }
    }
    address += size;
  }
#else
  return 0;
#endif
}

void give_free_memory_back() {
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

} // namespace marble
