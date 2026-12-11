#pragma once

// The forms of the verbs a construction with parts writes around them (the block families): a rearrangement of whole
// pieces of a register by exchanges.
//
//   permute(from, to)   the contents of each list of `from` moved onto the list at its place in `to`: the fewest
//                       exchanges of whole units of the register, a unit the largest piece every list is made of

#include "Construct/StepList.h"

namespace marble::construct::steps {

bool acceptsPermute(const StepBuilder &builder, Term node);
mlir::LogicalResult emitPermute(StepBuilder &builder, Term node);

} // namespace marble::construct::steps
