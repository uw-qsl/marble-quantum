#pragma once

// The compiler's count: how many pieces of MARBLE's own code have run in this process, as clang's execution counters
// count them (-fprofile-instr-generate puts one at every function's entry, loop body and branch). It is the measure
// the cost promise is tested by: no author places it, so no loop of MARBLE's own code escapes it. Code
// of the libraries MARBLE links (FLINT, GMP, MPFR, MLIR), of the standard library's and LLVM's headers and of the
// tests is not counted.
//
// Only the measure build counts (CMake's MARBLE_MEASURE, the `measure` preset); in every other build the count is a
// constant 0 and costs nothing. The count depends on the compiler and the build, so it never decides a result: tests
// and tools read it (math/tests/TestUtil.h, tests/work_measure.py, tools/measure_census.py), the compilation never
// does. Its counts are those of the binary or extension that calls it: each holds its own.

#include <cstdint>
#include <string_view>

namespace marble::math {

#if MARBLE_MEASURE
inline constexpr bool kCompilerCounts = true;
// The compiler's count so far in this process.
std::uint64_t compiler_count();
// Sets every count to 0, so that a profile written next holds only what ran after.
void reset_compiler_count();
// Writes the counts as a raw profile at `path`, for llvm-profdata and llvm-cov (tools/measure_lines.py); whether it
// was written.
bool write_compiler_profile(std::string_view path);
#else
inline constexpr bool kCompilerCounts = false;
constexpr std::uint64_t compiler_count() { return 0; }
inline void reset_compiler_count() {}
inline bool write_compiler_profile(std::string_view /*path*/) { return false; }
#endif

#if MARBLE_MEASURE_SELFTEST
// The measure build's self-test (math/tests/MeasureSelfTest.cpp): while on, Context::parse runs a loop that charges no
// step and is quadratic in the text's tokens, so that a growth test on the compiler's count fails where one on steps
// passes: it proves the instrument can fail, as MARBLE_ASAN_SELFTEST's pass does for the sanitizer. Never built
// outside the self-test.
void run_unmetered_loop_in_parse(bool on);
bool unmetered_loop_in_parse_runs();
#endif

} // namespace marble::math
