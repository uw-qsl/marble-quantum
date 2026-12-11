#pragma once

// Step 5c of the decider: proves e >= 0 on the box by a positive semidefinite quadratic form. Internal to math/lib.

#include <expected>

#include "LocalPoly.h"
#include "marble/math/Error.h"

namespace marble::math::detail {

class Meter;

// e >= 0 on the box, where every variable of e is at least 0, proved by a positive semidefinite quadratic form; false
// where this step does not prove it, and refused where the decision meter runs out.
std::expected<bool, Error> squares(const LocalPoly &e, Meter &meter);

} // namespace marble::math::detail
