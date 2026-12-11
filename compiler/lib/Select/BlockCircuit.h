#pragma once

// A block family's header read at a sum's class (Construct/ClassConstruction.h): the circuit it wrote, read into the
// node's plan (CircuitSteps.h) with the parts it builds, in the order the circuit first builds them.

#include <optional>
#include <vector>

#include "CircuitSteps.h"
#include "Construct/ClassConstruction.h"
#include "SumReading.h"

namespace marble::select {

struct BlockCircuit {
  StepsPlan plan;
  std::vector<construct::ChildCircuit> parts;
};

// The plan of `answer`'s circuit: a fresh code register prepared by the block register's value and unprepared by it,
// and between the two, steps under a code or under one of several codes: exchanges of whole units of the data
// register, a constant added to the block register, a part on qubits of the data register, and qubits moved onto
// fresh ones that are kept at 0. failure() after a diagnostic (a shape this reader does not know is a compiler fault).
mlir::FailureOr<BlockCircuit> readBlockCircuit(SumReading &reading, construct::declaration::ClassMatch &match,
                                               const construct::declaration::ClassAnswer &answer);

// The shared-pieces blocks of the reading's sum (Construct/SharedBlocks.h), or null where the header declines.
mlir::FailureOr<RealizationRef> sharedPieces(SumReading &reading);

// The weighted blocks of the reading's terms (Construct/WeightedBlocks.h), each term a summand whose values are given
// in the order of the header's placeholders (`low`: the block register lowest); null where the header declines.
mlir::FailureOr<RealizationRef>
weightedBlocks(SumReading &reading, const std::vector<std::vector<construct::declaration::ClassValue>> &summands,
               bool low);

} // namespace marble::select
