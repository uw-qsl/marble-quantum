// The temporary AND (Circuit/Qasm.h): a doubly controlled X onto its fresh qubit, and its uncompute as the only
// measurement: H, measure, and on a 1 a CZ of the controls (an X around each negative one) and an X putting the target
// back to |0>, so the qubit is reusable. The temporaries' qubits are one register's, tmp, a freed one reused by any later
// temporary (tmp[0] here serves the second AND; the width-2 temporary takes tmp[1] and tmp[2]); an ancilla still held at
// the end is postselected.
// RUN: marble-translate %s --circuit-to-qasm | FileCheck %s

// CHECK: OPENQASM 3.0;
// CHECK-NEXT: include "stdgates.inc";
// CHECK-NEXT: // output, lowest bit first: data[0], data[1], data[2]
// CHECK-NEXT: // postselect on |0>: a0[0]
// CHECK-NEXT: qubit[3] data;
// CHECK-NEXT: qubit[1] a0;
// CHECK-NEXT: qubit[3] tmp;
// CHECK-NEXT: bit m;
// CHECK-NEXT: ctrl @ negctrl @ x data[0], data[1], tmp[0];
// CHECK-NEXT: ctrl @ x tmp[0], a0[0];
// CHECK-NEXT: h tmp[0];
// CHECK-NEXT: m = measure tmp[0];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   cz data[0], data[1];
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   x tmp[0];
// CHECK-NEXT: }
// CHECK-NEXT: negctrl(2) @ x data[1], data[2], tmp[0];
// CHECK-NEXT: ctrl(2) @ x tmp[0], data[0], tmp[2];
// CHECK-NEXT: ctrl @ z tmp[2], a0[0];
// CHECK-NEXT: h tmp[2];
// CHECK-NEXT: m = measure tmp[2];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   cz tmp[0], data[0];
// CHECK-NEXT:   x tmp[2];
// CHECK-NEXT: }
// CHECK-NEXT: h tmp[0];
// CHECK-NEXT: m = measure tmp[0];
// CHECK-NEXT: if (m) {
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   x data[2];
// CHECK-NEXT:   cz data[1], data[2];
// CHECK-NEXT:   x data[1];
// CHECK-NEXT:   x data[2];
// CHECK-NEXT:   x tmp[0];
// CHECK-NEXT: }

circuit.circuit @ands {
  %d = circuit.input : !circuit.reg<3>
  %a = circuit.alloc : !circuit.reg<1>
  %t = circuit.alloc temporary : !circuit.reg<1>
  circuit.and %t[0] ctrl(%d[0], neg %d[1]) : !circuit.reg<1>, !circuit.reg<3>, !circuit.reg<3>
  circuit.x %a[0] ctrl(%t[0]) : !circuit.reg<1>, !circuit.reg<1>
  circuit.unand %t[0] ctrl(%d[0], neg %d[1]) : !circuit.reg<1>, !circuit.reg<3>, !circuit.reg<3>
  circuit.free %t : !circuit.reg<1>
  %u = circuit.alloc temporary : !circuit.reg<1>
  %w = circuit.alloc temporary : !circuit.reg<2>
  circuit.and %u[0] ctrl(neg %d[1], neg %d[2]) : !circuit.reg<1>, !circuit.reg<3>, !circuit.reg<3>
  circuit.and %w[1] ctrl(%u[0], %d[0]) : !circuit.reg<2>, !circuit.reg<1>, !circuit.reg<3>
  circuit.z %a[0] ctrl(%w[1]) : !circuit.reg<1>, !circuit.reg<2>
  circuit.unand %w[1] ctrl(%u[0], %d[0]) : !circuit.reg<2>, !circuit.reg<1>, !circuit.reg<3>
  circuit.unand %u[0] ctrl(neg %d[1], neg %d[2]) : !circuit.reg<1>, !circuit.reg<3>, !circuit.reg<3>
  circuit.free %w : !circuit.reg<2>
  circuit.free %u : !circuit.reg<1>
  circuit.output %d[0], %d[1], %d[2] : !circuit.reg<3>, !circuit.reg<3>, !circuit.reg<3>
}
