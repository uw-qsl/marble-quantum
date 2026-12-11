#pragma once

#include "Construct/Construction.h"

namespace marble::construct {

// The branch rotations for the weights g0 and g1, scaled down by max(|g0|, |g1|).
std::vector<math::XId> bitThetas(math::ExactExprs &exact, math::XId g0, math::XId g1);
void bitLemma(math::ExactExprs &exact, llvm::ArrayRef<math::XId> theta, math::XId times, bool classify,
              select::Inventory &inventory);

} // namespace marble::construct
