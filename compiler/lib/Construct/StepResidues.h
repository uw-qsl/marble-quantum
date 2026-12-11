#pragma once

// A residue (c·x + b) mod M computed into a register r (RegisterDiagonal's small register): the forms and kinds of
// `add(r, k, M, 0)`, the modular add of a constant, and of the run of such adds of c·2^j, one under each bit j of x.

#include "Construct/StepList.h"

namespace marble::construct::steps {

// add(r, k, M, 0): r ← (r + k) mod M on r's values below M (nothing at k = 0 mod M; M a power of 2: the constant
// adder; else the modular adder, its flag a temporary). Backwards: the add of −k mod M (not the gates reversed).
[[nodiscard]] bool acceptsModularAdd(const StepBuilder &builder, Term node);
mlir::LogicalResult emitModularAdd(StepBuilder &builder, Term node);

// repeat(Range(x.width()), j -> controlled_by(x.bit(j), add(r, c * power_of_two(j), M, 0))): r ← (r + c·x) mod M, c
// and M closed. One step whose block is the body (written once per bit, bit 0 first; backwards from the top bit, each
// add of −c·2^j mod M), priced over every bit at once: the adds of the doubling residues c·2^j mod M counted exactly,
// their largest carries and their flag one stretch (the body's carries read the bit, which no summation over the
// repeat's index of gate groups alone can price).
[[nodiscard]] bool acceptsResidueRun(const StepBuilder &builder, Term node);
mlir::LogicalResult emitResidueRun(StepBuilder &builder, Term node);

extern const StepKind modularAdd, residueRun;

} // namespace marble::construct::steps
