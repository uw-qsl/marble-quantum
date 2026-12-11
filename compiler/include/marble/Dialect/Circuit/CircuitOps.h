#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"

#include "marble/Dialect/Circuit/CircuitAttrs.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Circuit/CircuitTypes.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#define GET_OP_CLASSES
#include "marble/Dialect/Circuit/CircuitOps.h.inc"
#pragma clang diagnostic pop

namespace marble::circuit {

// A qubit: a register and a position in it.
struct Qubit {
  mlir::Value reg;
  unsigned bit = 0;
  friend bool operator==(const Qubit &, const Qubit &) = default;
};
// A control: a qubit, on |1⟩, or on |0⟩ where `value` is false.
struct Control {
  Qubit qubit;
  bool value = true;
  friend bool operator==(const Control &, const Control &) = default;
};

// Wires whose basis value the gate can change, even when it is controlled.
llvm::SmallVector<Qubit, 2> basisChangingTargets(mlir::Operation *operation);

// A gate's targets and controls, as its operands and attributes hold them (CircuitOps.td's Circuit_GateOp).
template <class Gate> Qubit target(Gate gate, unsigned k) {
  return Qubit{gate.getRegs()[k], static_cast<unsigned>(gate.getBits()[k])};
}
template <class Gate> llvm::SmallVector<Control> controls(Gate gate) {
  llvm::SmallVector<Control> out;
  for (unsigned k = Gate::kTargets; k < gate.getRegs().size(); ++k) {
    out.push_back(Control{Qubit{gate.getRegs()[k], static_cast<unsigned>(gate.getBits()[k])},
                          gate.getControlValues()[k - Gate::kTargets]});
  }
  return out;
}

} // namespace marble::circuit
