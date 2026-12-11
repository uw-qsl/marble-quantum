// An angle of huge magnitude is refused, not a crash (its turn's integer was made at the
// angle's size, 2^(2^64), a FLINT abort; exp(10^30) too, and (1/3)^(-10^12) a bus error).
// RUN: not marble-translate %s --circuit-to-qasm -split-input-file 2>&1 | FileCheck %s

// CHECK: error: an angle whose turn is not decided: 2^18446744073709551616
circuit.circuit @a {
  %d = circuit.input : !circuit.reg<2>
  circuit.ry %d[0] angle "2^(2^64)" : !circuit.reg<2>
  circuit.output %d[0], %d[1] : !circuit.reg<2>, !circuit.reg<2>
}

// -----

// CHECK: error: an angle whose turn is not decided: exp(
circuit.circuit @b {
  %d = circuit.input : !circuit.reg<2>
  circuit.ry %d[0] angle "exp(10^30)" : !circuit.reg<2>
  circuit.output %d[0], %d[1] : !circuit.reg<2>, !circuit.reg<2>
}

// -----

// CHECK: error: an angle whose turn is not decided: 1 / (1/3)^1000000000000
circuit.circuit @c {
  %d = circuit.input : !circuit.reg<2>
  circuit.ry %d[0] angle "(1/3)^(-(10^12))" : !circuit.reg<2>
  circuit.output %d[0], %d[1] : !circuit.reg<2>, !circuit.reg<2>
}
