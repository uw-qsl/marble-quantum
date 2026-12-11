// The AddressSanitizer options every executable of an address-sanitized build starts from (marble_cxx_target adds this
// file to each). ASAN_OPTIONS still sets any of them, one by one, so a run by hand reports what the check reports
// (tools/lib.sh sets the same two, and more).
//
// allow_user_poisoning=0: the toolchain's MLIR is built without AddressSanitizer. LLVM's bump allocator is header code,
// so two copies of it work on MLIR's attribute storage: ours marks each block it opens unreadable but for the piece it
// hands out, MLIR's marks nothing, and an attribute MLIR then stores in that block reads as misused memory though it is
// not (CircuitTest's AttributesMlirStoresBesideOursReadCleanly). Heap, stack and global checks stay; an overflow from
// one bump allocation into the next is no longer seen.
// detect_stack_use_after_return=1: a coroutine that starts suspended and reads a temporary of its caller's expression,
// after that expression has ended, is reported.

#if defined(__SANITIZE_ADDRESS__)
#define MARBLE_ADDRESS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MARBLE_ADDRESS_SANITIZER 1
#endif
#endif

#ifdef MARBLE_ADDRESS_SANITIZER
#include <sanitizer/asan_interface.h>

// NOLINTBEGIN(bugprone-reserved-identifier): the runtime's own name
extern "C" __attribute__((visibility("default"), used)) const char *__asan_default_options() {
  return "allow_user_poisoning=0:detect_stack_use_after_return=1";
}
// NOLINTEND(bugprone-reserved-identifier)
#endif
