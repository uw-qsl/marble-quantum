// The registers (Circuit/Qasm.h): the data input is `data`; the data output is a list of qubits that may lie in several
// registers (named in a comment, lowest bit first); every other qubit still held is postselected, the data input's
// among them, and a freed temporary is not.
// RUN: marble-translate %s --circuit-to-qasm | FileCheck %s

// CHECK: OPENQASM 3.0;
// CHECK-NEXT: include "stdgates.inc";
// CHECK-NEXT: // output, lowest bit first: a0[1], data[1], a0[0]
// CHECK-NEXT: // postselect on |0>: data[0], a1[0]
// CHECK-NEXT: qubit[2] data;
// CHECK-NEXT: qubit[2] a0;
// CHECK-NEXT: qubit[1] a1;
// CHECK-NEXT: qubit[2] tmp;
// CHECK-NEXT: x tmp[0];
// CHECK-NEXT: x tmp[0];
// CHECK-NEXT: swap data[0], a0[1];
// CHECK-NEXT: h a1[0];

circuit.circuit @shuffled {
  %d = circuit.input : !circuit.reg<2>
  %a = circuit.alloc : !circuit.reg<2>
  %f = circuit.alloc : !circuit.reg<1>
  %t = circuit.alloc temporary : !circuit.reg<2>
  circuit.x %t[0] : !circuit.reg<2>
  circuit.x %t[0] : !circuit.reg<2>
  circuit.free %t : !circuit.reg<2>
  circuit.swap %d[0], %a[1] : !circuit.reg<2>, !circuit.reg<2>
  circuit.h %f[0] : !circuit.reg<1>
  circuit.output %a[1], %d[1], %a[0] : !circuit.reg<2>, !circuit.reg<2>, !circuit.reg<2>
}
