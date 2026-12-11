#pragma once

#include "mlir/IR/Dialect.h"

#include "marble/Dialect/Marble/MarbleDialect.h"

#include "marble/Dialect/Circuit/CircuitDialect.h.inc"

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace marble {

// Adds the circuit dialect to `registry`, with the marble dialect it depends on.
void registerCircuitDialect(mlir::DialectRegistry &registry);

} // namespace marble
