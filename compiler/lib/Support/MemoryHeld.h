#pragma once

// The memory the process holds now, as the system counts it against the process, in bytes: macOS's physical footprint
// (compressed memory included); on Linux the resident pages and the swapped ones. 0 where the system gives no reading.
// Read with the system's calls alone, into a buffer on the stack, so that reading allocates nothing and links nothing:
// the memory net reads it (ProcessMemory.h), and so does a test library that stands beside a process's own allocator
// and libraries (compiler/unittests/WatchMemoryTestLibrary.cpp).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <fcntl.h>
#endif

namespace marble {

namespace memory_held_detail {
#if !defined(__APPLE__)
// A /proc file's text, read whole into `buffer` (`size` bytes, the last kept for its end), or empty where it cannot be
// read. The files read here are far shorter than the buffer.
inline const char *procText(const char *path, char *buffer, std::size_t size) {
  std::size_t got = 0;
  const int file = open(path, O_RDONLY | O_CLOEXEC);
  if (file >= 0) {
    for (ssize_t part = 0; got + 1 < size && (part = read(file, buffer + got, size - 1 - got)) > 0;) {
      got += static_cast<std::size_t>(part);
    }
    close(file);
  }
  buffer[got] = '\0';
  return buffer;
}

// The decimal number at the start of `text`, after spaces; 0 where there is none.
inline std::uint64_t leadingNumber(const char *text) { return std::strtoull(text, nullptr, 10); }
#endif
} // namespace memory_held_detail

inline std::uint64_t memory_held_by_the_process() {
#if defined(__APPLE__)
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  // the system's call takes its info as an array of integers
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
    return 0;
  }
  return info.phys_footprint;
#else
  using memory_held_detail::leadingNumber;
  using memory_held_detail::procText;
  std::array<char, 16384> text;
  std::uint64_t bytes = 0;
  // size, then resident, in pages
  if (const char *resident = std::strchr(procText("/proc/self/statm", text.data(), text.size()), ' ')) {
    bytes += leadingNumber(resident) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
  }
  if (const char *swap = std::strstr(procText("/proc/self/status", text.data(), text.size()), "VmSwap:")) {
    bytes += leadingNumber(swap + std::strlen("VmSwap:")) * 1024; // in kB
  }
  return bytes;
#endif
}

} // namespace marble
