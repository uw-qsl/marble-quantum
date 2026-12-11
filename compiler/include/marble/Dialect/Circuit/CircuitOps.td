#ifndef MARBLE_DIALECT_CIRCUIT_CIRCUITOPS_TD
#define MARBLE_DIALECT_CIRCUIT_CIRCUITOPS_TD

include "mlir/IR/SymbolInterfaces.td"
include "marble/Dialect/Circuit/CircuitDialect.td"
include "marble/Dialect/Circuit/CircuitAttrs.td"
include "marble/Dialect/Circuit/CircuitTypes.td"

def Circuit_CircuitOp : Circuit_Op<"circuit", [Symbol, IsolatedFromAbove, SingleBlock, NoTerminator,
                                               NoRegionArguments]> {
  let summary = "a circuit at one target size: its registers, its gates, and what it postselects";
  let description = [{
    The body declares the data input (circuit.input), allocates registers in |0⟩ (circuit.alloc), applies gates, and
    ends by naming the data output (circuit.output) and postselecting every other register it still holds on |0⟩
    (circuit.postselect). A temporary is returned clean and freed (circuit.free).
  }];
  let arguments = (ins SymbolNameAttr:$sym_name);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$sym_name attr-dict-with-keyword $body";
  let hasRegionVerifier = 1;
}

def Circuit_InputOp : Circuit_Op<"input"> {
  let summary = "the data input: the register the encoded matrix's columns are read from";
  let results = (outs Circuit_RegisterType:$reg);
  let assemblyFormat = "attr-dict `:` type($reg)";
}

def Circuit_AllocOp : Circuit_Op<"alloc"> {
  let summary = "a register of qubits in |0⟩; a temporary one (an AND's target, a carry) is returned clean and freed";
  let arguments = (ins UnitAttr:$temporary);
  let results = (outs Circuit_RegisterType:$reg);
  let assemblyFormat = "(`temporary` $temporary^)? attr-dict `:` type($reg)";
}

def Circuit_FreeOp : Circuit_Op<"free"> {
  let summary = "a temporary register, back in |0⟩, released for reuse";
  let arguments = (ins Circuit_RegisterType:$reg);
  let assemblyFormat = "$reg attr-dict `:` type($reg)";
}

def Circuit_OutputOp : Circuit_Op<"output"> {
  let summary = "the data output: the qubits the encoded matrix's rows are read from, at the end, the lowest bit first";
  let description = [{
    `circuit.output %r[0], %r[1], %a[0] : types`: a row's value is read from these qubits, little-endian; they may lie
    in several registers. Every other qubit still held is postselected on |0⟩.
  }];
  let arguments = (ins Variadic<Circuit_RegisterType>:$regs, DenseI64ArrayAttr:$bits);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Circuit_PostselectOp : Circuit_Op<"postselect"> {
  let summary = "every qubit of the register projected on |0⟩, at the end (a flag, an ancilla, a scaling qubit)";
  let arguments = (ins Circuit_RegisterType:$reg);
  let assemblyFormat = "$reg attr-dict `:` type($reg)";
}

// A gate: its targets, then its controls, each a register and a position; a control is on |1⟩, or on |0⟩ where
// its value is false. Printed `circuit.ry %r[1] ctrl(%c[0], neg %c[2]) angle "2 * arccos(1/3)" : types`.
class Circuit_GateOp<string mnemonic, int targetCount, bit hasAngle> : Circuit_Op<mnemonic> {
  let arguments = (ins Variadic<Circuit_RegisterType>:$regs, DenseI64ArrayAttr:$bits,
                       DenseBoolArrayAttr:$controlValues, OptionalAttr<Circuit_AngleAttr>:$angle);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    static constexpr unsigned kTargets = }] # targetCount # [{;
    static constexpr bool kAngle = }] # !if(hasAngle, "true", "false") # [{;
  }];
}

def Circuit_XOp : Circuit_GateOp<"x", 1, 0> { let summary = "X"; }
def Circuit_ZOp : Circuit_GateOp<"z", 1, 0> { let summary = "Z"; }
def Circuit_HOp : Circuit_GateOp<"h", 1, 0> { let summary = "the Hadamard"; }
def Circuit_SOp : Circuit_GateOp<"s", 1, 0> { let summary = "S = P(π/2)"; }
def Circuit_SdgOp : Circuit_GateOp<"sdg", 1, 0> { let summary = "S†"; }
def Circuit_TOp : Circuit_GateOp<"t", 1, 0> { let summary = "T = P(π/4)"; }
def Circuit_TdgOp : Circuit_GateOp<"tdg", 1, 0> { let summary = "T†"; }
def Circuit_SwapOp : Circuit_GateOp<"swap", 2, 0> { let summary = "SWAP of its two targets"; }
def Circuit_RyOp : Circuit_GateOp<"ry", 1, 1> { let summary = "Ry(θ) = [[cos θ/2, −sin θ/2], [sin θ/2, cos θ/2]]"; }
def Circuit_RzOp : Circuit_GateOp<"rz", 1, 1> { let summary = "Rz(θ) = diag(e^{−iθ/2}, e^{iθ/2})"; }
def Circuit_PhaseOp : Circuit_GateOp<"p", 1, 1> { let summary = "P(θ) = diag(1, e^{iθ})"; }
def Circuit_GPhaseOp : Circuit_GateOp<"gphase", 0, 1> {
  let summary = "the global phase e^{iθ}; controlled, a phase on its controls";
}
def Circuit_AndOp : Circuit_GateOp<"and", 1, 0> {
  let summary = "the temporary AND: its target, a fresh |0⟩, set to the AND of its two controls (4 T)";
}
def Circuit_UnandOp : Circuit_GateOp<"unand", 1, 0> {
  let summary = "the AND's uncompute: its target, holding the AND of its two controls, back to |0⟩ (0 T)";
}

#endif  // MARBLE_DIALECT_CIRCUIT_CIRCUITOPS_TD
