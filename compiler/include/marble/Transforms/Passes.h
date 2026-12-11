#pragma once

// The marble dialect's passes, declared in Passes.td, each anchored on a marble.program:
// --marble-unfold (Unfold.cpp); --marble-cut (Cut.cpp); --marble-normalize, --marble-apply-rule,
// --marble-verify-normal and --marble-pieces (Normalize.cpp). What they do to one program, for the entry points, is
// Programs.h; the test passes are TestPasses.cpp's.

#include <memory>

#include "mlir/Pass/Pass.h"

namespace marble {

// Whether the dev checks run by default: in the builds with assertions (dev, asan), where --marble-normalize's fork
// check is on unless set; in every build it is a pass option.
#ifdef NDEBUG
inline constexpr bool kDevChecks = false;
#else
inline constexpr bool kDevChecks = true;
#endif

#define GEN_PASS_DECL
#include "marble/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "marble/Transforms/Passes.h.inc"

} // namespace marble
