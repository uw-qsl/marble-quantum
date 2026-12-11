#pragma once

namespace marble {

// Registers the test passes with MLIR's pass registry, for marble-opt: --marble-test-count-smoke,
// --marble-test-same-attr (and, in a build with MARBLE_ASAN_SELFTEST, --marble-test-asan-use-after-erase).
void registerTestPasses();

} // namespace marble
