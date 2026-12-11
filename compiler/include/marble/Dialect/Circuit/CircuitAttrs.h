#pragma once

#include <string>

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/Hashing.h"

#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
// An exact expression's id as an attribute parameter: canonical, since expressions are hash-consed.
inline ::llvm::hash_code hash_value(XId id) { return ::llvm::hash_value(id.value); }
} // namespace marble::math

#define GET_ATTRDEF_CLASSES
#include "marble/Dialect/Circuit/CircuitAttrs.h.inc"

namespace marble::circuit {

// An angle from its text, as #circuit.angle<"…"> and a gate's `angle "…"` read it: a closed exact expression decided
// real, so that text such as "I" or "log(-1)" is rejected with a diagnostic at the parser.
mlir::FailureOr<AngleAttr> parseAngle(mlir::AsmParser &parser, llvm::StringRef text);

} // namespace marble::circuit
