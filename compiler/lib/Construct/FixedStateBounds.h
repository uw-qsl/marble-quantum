#pragma once

// Bounds from the fixed factors of a separable matrix such as u vᵀ.

#include "Construct/Dense.h"

namespace marble::construct {

std::optional<select::Inventory> rankOneDenseFloor(math::ExactExprs &exact, const Leaf &leaf,
                                                   const DenseWidths &widths);
std::optional<select::Inventory> rankOneCompressionFloor(math::ExactExprs &exact, const Leaf &leaf, unsigned width);

} // namespace marble::construct
