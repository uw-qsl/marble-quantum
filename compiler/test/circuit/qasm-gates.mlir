// OpenQASM 3 (Circuit/Qasm.h): every gate, spelled as stdgates.inc spells it, controls as modifiers in runs of one
// value (`ctrl(2) @ negctrl @`), at most two for the temporary AND and one for any other gate: a gate under more is its
// AND ladder (the ladder's temporaries tmp[0], tmp[1], ..., the gate under the last, the ladder uncomputed backwards: a
// measured uncompute and a corrected CZ), a controlled SWAP its Fredkin, each
// angle a rational multiple of π exactly, π first, or its correctly rounded double with its exact form in a comment, a global phase with and without controls; the data register
// `data`, the ancillas a0, a1, ... in allocation order; the output and the qubits to postselect in comments.
// RUN: marble-translate %s --circuit-to-qasm | FileCheck %s

// CHECK: OPENQASM 3.0;
// CHECK-NEXT: include "stdgates.inc";
// CHECK-NEXT: // output, lowest bit first: data[0], data[1], data[2]
// CHECK-NEXT: // postselect on |0>: a0[0], a1[0], a1[1]
// CHECK-NEXT: qubit[3] data;
// CHECK-NEXT: qubit[1] a0;
// CHECK-NEXT: qubit[2] a1;
// CHECK-NEXT: qubit[3] tmp;
// CHECK-NEXT: bit m;
// CHECK-NEXT: x data[0];
// CHECK-NEXT: z data[1];
// CHECK-NEXT: h data[2];
// CHECK-NEXT: s data[0];
// CHECK-NEXT: sdg data[1];
// CHECK-NEXT: t data[2];
// CHECK-NEXT: tdg data[0];
// CHECK-NEXT: swap data[1], data[2];
// CHECK-NEXT: ry(1.1278852827212578) a0[0]; // pi - 2 * arccos(1/7 * sqrt(14))
// CHECK-NEXT: rz(pi/3) a1[0];
// CHECK-NEXT: p(pi/4) a1[1];
// CHECK-NEXT: gphase(pi);
// CHECK-NEXT: ctrl @ x data[0], data[1];
// CHECK-NEXT: negctrl @ z data[0], data[2];
// CHECK-NEXT: ctrl(2) @ x data[0], data[1], tmp[0];
// CHECK-NEXT: ctrl @ x tmp[0], a0[0];
// CHECK-NEXT: h tmp[0];
// CHECK-NEXT: m = measure tmp[0];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   cz data[0], data[1];
// CHECK-NEXT:   x tmp[0];
// CHECK-NEXT: }
// CHECK-NEXT: ctrl @ negctrl @ x data[0], data[1], tmp[0];
// CHECK-NEXT: ctrl(2) @ x tmp[0], a1[0], tmp[1];
// CHECK-NEXT: ctrl @ h tmp[1], data[2];
// CHECK-NEXT: h tmp[1];
// CHECK-NEXT: m = measure tmp[1];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   cz tmp[0], a1[0];
// CHECK-NEXT:   x tmp[1];
// CHECK-NEXT: }
// CHECK-NEXT: h tmp[0];
// CHECK-NEXT: m = measure tmp[0];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   cz data[0], data[1];
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   x tmp[0];
// CHECK-NEXT: }
// CHECK-NEXT: negctrl(2) @ x data[0], a1[0], tmp[0];
// CHECK-NEXT: ctrl(2) @ x tmp[0], data[1], tmp[1];
// CHECK-NEXT: ctrl @ x a1[1], data[2];
// CHECK-NEXT: ctrl(2) @ x tmp[1], data[2], tmp[2];
// CHECK-NEXT: ctrl @ x tmp[2], a1[1];
// CHECK-NEXT: h tmp[2];
// CHECK-NEXT: m = measure tmp[2];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   cz tmp[1], data[2];
// CHECK-NEXT:   x tmp[2];
// CHECK-NEXT: }
// CHECK-NEXT: ctrl @ x a1[1], data[2];
// CHECK-NEXT: h tmp[1];
// CHECK-NEXT: m = measure tmp[1];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   cz tmp[0], data[1];
// CHECK-NEXT:   x tmp[1];
// CHECK-NEXT: }
// CHECK-NEXT: h tmp[0];
// CHECK-NEXT: m = measure tmp[0];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   x data[0];
// CHECK-NEXT:   x a1[0];
// CHECK-NEXT:   cz data[0], a1[0];
// CHECK-NEXT:   x data[0];
// CHECK-NEXT:   x a1[0];
// CHECK-NEXT:   x tmp[0];
// CHECK-NEXT: }
// CHECK-NEXT: ctrl @ gphase(pi/2) data[1];
// CHECK-NEXT: ctrl @ ry(1.1278852827212578) a0[0], data[2]; // pi - 2 * arccos(1/7 * sqrt(14))

circuit.circuit @gates {
  %d = circuit.input : !circuit.reg<3>
  %a = circuit.alloc : !circuit.reg<1>
  %b = circuit.alloc : !circuit.reg<2>
  circuit.x %d[0] : !circuit.reg<3>
  circuit.z %d[1] : !circuit.reg<3>
  circuit.h %d[2] : !circuit.reg<3>
  circuit.s %d[0] : !circuit.reg<3>
  circuit.sdg %d[1] : !circuit.reg<3>
  circuit.t %d[2] : !circuit.reg<3>
  circuit.tdg %d[0] : !circuit.reg<3>
  circuit.swap %d[1], %d[2] : !circuit.reg<3>, !circuit.reg<3>
  circuit.ry %a[0] angle "2 * arccos(sqrt(5/7))" : !circuit.reg<1>
  circuit.rz %b[0] angle "pi / 3" : !circuit.reg<2>
  circuit.p %b[1] angle "pi / 4" : !circuit.reg<2>
  circuit.gphase angle "pi"
  circuit.x %d[1] ctrl(%d[0]) : !circuit.reg<3>, !circuit.reg<3>
  circuit.z %d[2] ctrl(neg %d[0]) : !circuit.reg<3>, !circuit.reg<3>
  circuit.x %a[0] ctrl(%d[0], %d[1]) : !circuit.reg<1>, !circuit.reg<3>, !circuit.reg<3>
  circuit.h %d[2] ctrl(%d[0], neg %d[1], %b[0]) : !circuit.reg<3>, !circuit.reg<3>, !circuit.reg<3>, !circuit.reg<2>
  circuit.swap %d[2], %b[1] ctrl(neg %d[0], neg %b[0], %d[1]) : !circuit.reg<3>, !circuit.reg<2>, !circuit.reg<3>, !circuit.reg<2>, !circuit.reg<3>
  circuit.gphase ctrl(%d[1]) angle "pi / 2" : !circuit.reg<3>
  circuit.ry %d[2] ctrl(%a[0]) angle "2 * arccos(sqrt(5/7))" : !circuit.reg<3>, !circuit.reg<1>
  circuit.output %d[0], %d[1], %d[2] : !circuit.reg<3>, !circuit.reg<3>, !circuit.reg<3>
}
