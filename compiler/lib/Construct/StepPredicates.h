#pragma once

// Boolean tests of a coordinate computed into flag qubits (PredicateDiagonal's circuit): the forms and kinds of
// `compute(test, flag)` for a test of the coordinates (no qubit in it) and of a repeat of such computes over the items
// of a range, unrolled where the list is built (each item's test has its own comparisons).

#include "Construct/StepList.h"

namespace marble::construct::steps {

// compute(test, flag): the flag ^= the coordinate test, its comparisons and conjunctions on the scratch qubits the
// steps of the enclosing fresh scope share, computed without the controls in force, the flag toggled under them, the
// scratch uncomputed; a test decided on every value is one X on the flag where it holds, else nothing.
[[nodiscard]] bool acceptsCoordinateTest(const StepBuilder &builder, Term node);
mlir::LogicalResult emitCoordinateTest(StepBuilder &builder, Term node);

// repeat(items, f -> compute(test(f), flag(f))): one compute per item, each read at its item, in one step whose block
// holds them, priced as written (each compute a stretch of its own: price_block_in_order).
[[nodiscard]] bool acceptsComputesOfTests(const StepBuilder &builder, Term node);
mlir::LogicalResult emitComputesOfTests(StepBuilder &builder, Term node);

extern const StepKind coordinateTestFlag, unrolledItems;

} // namespace marble::construct::steps
