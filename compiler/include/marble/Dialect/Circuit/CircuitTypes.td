#ifndef MARBLE_DIALECT_CIRCUIT_CIRCUITTYPES_TD
#define MARBLE_DIALECT_CIRCUIT_CIRCUITTYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "marble/Dialect/Circuit/CircuitDialect.td"

// A register of `width` qubits, bit k its k-th (little-endian: bit 0 holds a value's lowest bit).
def Circuit_RegisterType : TypeDef<Circuit_Dialect, "Register"> {
  let mnemonic = "reg";
  let summary = "a register of qubits, of concrete width";
  let parameters = (ins "unsigned":$width);
  let assemblyFormat = "`<` $width `>`";
}

#endif  // MARBLE_DIALECT_CIRCUIT_CIRCUITTYPES_TD
