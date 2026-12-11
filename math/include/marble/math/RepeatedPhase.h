#pragma once

#include "marble/math/ExactExpr.h"

namespace marble::math {

// The 0/1 indicator of a real phase other than a whole turn, if proved.
std::optional<XId> phase_is_nonidentity(ExactExprs &exact, XId angle);

struct RepeatedPhase {
  XId angle;
  std::optional<XId> present;
};

// One phase equivalent to `copies` identical phases, with a presence proof
// where available. The copy count is a nonnegative integer expression.
RepeatedPhase repeat_phase(ExactExprs &exact, XId angle, XId copies);

} // namespace marble::math
