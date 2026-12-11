#pragma once

// The forms and kinds that loaded values bring to the step list (StepList.h): a rotation of one qubit multiplexed on
// the values of the coordinates a weight reads (PerValueDiagonal, TableDiagonal), and the rotations of a step function
// above its cuts (IntervalProductDiagonal). Each is a general shape of a verb: `for_each_value_of` with rotations of
// one outside qubit as its body, and `repeat` over the changes of a step function with a rotation controlled by the
// register being at least the cut. Each kind calls its gadget (circuit::multiplexedRy / multiplexedRz,
// circuit::withAtLeast) and prices with its lemma.
//
// The forms are listed in the loaded-values block of verbForms() (StepVerbs.cpp). The readers they ask of the list's
// OperandReader (decided, coordinateWires, coordinateExtents, coordinatesFound, stepArguments) are the core's.

#include "Construct/StepList.h"

namespace marble::construct::steps {

extern const StepKind rotationMultiplexedOnRegister, rotationAboveCuts;

// for_each_value_of(coordinates, values -> rotate_y(q, ...) [then rotate_z(q, ...)], otherwise rotate_y(q, ...)).
[[nodiscard]] bool acceptsMultiplexedRotation(const StepBuilder &builder, Term node);
mlir::LogicalResult emitMultiplexedRotation(StepBuilder &builder, Term node);
// repeat(steps.changes(), change -> controlled_by(q >= steps.cut(change), rotate_y(flag, ...))).
[[nodiscard]] bool acceptsRotationAboveCuts(const StepBuilder &builder, Term node);
mlir::LogicalResult emitRotationAboveCuts(StepBuilder &builder, Term node);
mlir::LogicalResult emitRotationAboveCuts(StepBuilder &builder, Term node, bool withFirst);
// sequence(rotate_y(q, a), repeat(steps.changes(), ... rotate_y(q, ...)), rest...): the rotation and its changes as one
// step (the ladder writes and prices the first rotation with the changes), the rest read as usual.
[[nodiscard]] bool acceptsRotationThenChanges(const StepBuilder &builder, Term node);
mlir::LogicalResult emitRotationThenChanges(StepBuilder &builder, Term node);

} // namespace marble::construct::steps
