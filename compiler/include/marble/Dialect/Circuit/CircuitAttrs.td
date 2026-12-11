#ifndef MARBLE_DIALECT_CIRCUIT_CIRCUITATTRS_TD
#define MARBLE_DIALECT_CIRCUIT_CIRCUITATTRS_TD

include "mlir/IR/AttrTypeBase.td"
include "marble/Dialect/Circuit/CircuitDialect.td"

// An angle: a closed exact expression of the marble dialect's arena (ExactExpr.h), printed and read as its text.
def Circuit_AngleAttr : AttrDef<Circuit_Dialect, "Angle"> {
  let mnemonic = "angle";
  let summary = "an angle, a closed exact expression";
  let parameters = (ins "::marble::math::XId":$id);
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    [[nodiscard]] std::string text() const;
  }];
}

#endif  // MARBLE_DIALECT_CIRCUIT_CIRCUITATTRS_TD
