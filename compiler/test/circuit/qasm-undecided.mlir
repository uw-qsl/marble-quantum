// An angle whose turn in its period or whose sign no exact decision settles is an error at its circuit, never a guess
// (the file writes the angle's own value): 1/(e^(10^−400) − 1), past what the enclosures resolve,
// has no decided turn; cos(2π/7) + cos(4π/7) + cos(6π/7) + 1/2 is 0 by an identity no rule knows, its sign not decided.
// RUN: not marble-translate %s --split-input-file --circuit-to-qasm 2>&1 | FileCheck %s

// CHECK: error: an angle whose turn is not decided: 1 / (-1 + exp(1/10{{0+}}))
circuit.circuit @no_turn {
  %d = circuit.input : !circuit.reg<1>
  circuit.ry %d[0] angle "1 / (exp(1 / 10^400) - 1)" : !circuit.reg<1>
  circuit.output %d[0] : !circuit.reg<1>
}

// -----

// CHECK: error: an angle whose sign is not decided: 1/2 + cos(2/7 * pi) - cos(3/7 * pi) - cos(1/7 * pi)
circuit.circuit @no_sign {
  %d = circuit.input : !circuit.reg<1>
  circuit.ry %d[0] angle "cos(2 * pi / 7) + cos(4 * pi / 7) + cos(6 * pi / 7) + 1 / 2" : !circuit.reg<1>
  circuit.output %d[0] : !circuit.reg<1>
}
