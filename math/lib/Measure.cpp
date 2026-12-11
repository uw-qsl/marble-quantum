#include "marble/math/Measure.h"

#if MARBLE_MEASURE

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <string>
#include <string_view>

// The profile runtime's interface (compiler-rt's InstrProfiling.h and profile/instr_prof_interface.h), whose names are
// fixed by the runtime.
// NOLINTBEGIN(bugprone-reserved-identifier): the runtime's own names
extern "C" {
char *__llvm_profile_begin_counters(void);
char *__llvm_profile_end_counters(void);
void __llvm_profile_reset_counters(void);
void __llvm_profile_set_filename(const char *name);
int __llvm_profile_write_file(void);
// Defined here, it keeps the runtime's own definition out of the link, and with it the object that registers a write
// of the profile when the process ends (clang's "using the profiling runtime without static initializers"): a profile
// is written only where write_compiler_profile is asked, never as a file left in the working directory.
int __llvm_profile_runtime = 0;
}
// NOLINTEND(bugprone-reserved-identifier)

namespace marble::math {

// Not counted itself: the sum reads every counter, and counting its own loop would add their number to each reading.
__attribute__((no_profile_instrument_function)) std::uint64_t compiler_count() {
  const char *begin = __llvm_profile_begin_counters();
  const char *end = __llvm_profile_end_counters();
  // Each counter is 8 bytes in the default mode, the one the measure build uses (no single-byte coverage).
  const std::size_t counters = static_cast<std::size_t>(end - begin) / sizeof(std::uint64_t);
  const std::span<const std::uint64_t> counts(reinterpret_cast<const std::uint64_t *>(begin), counters);
  return std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
}

void reset_compiler_count() { __llvm_profile_reset_counters(); }

bool write_compiler_profile(std::string_view path) {
  // The runtime keeps the name's pointer, so the name outlives the call.
  static std::string name;
  name = path;
  __llvm_profile_set_filename(name.c_str());
  return __llvm_profile_write_file() == 0;
}

#if MARBLE_MEASURE_SELFTEST
namespace {
bool unmetered_loop_in_parse = false; // the self-test's switch
} // namespace

void run_unmetered_loop_in_parse(bool on) { unmetered_loop_in_parse = on; }
bool unmetered_loop_in_parse_runs() { return unmetered_loop_in_parse; }
#endif

} // namespace marble::math

#endif
