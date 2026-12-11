// Several circuits in one module: each is a program, separated by a comment line.
// RUN: marble-translate %s --circuit-to-qasm | FileCheck %s

// CHECK: OPENQASM 3.0;
// CHECK-NEXT: include "stdgates.inc";
// CHECK-NEXT: // output, lowest bit first: data[0]
// CHECK-NEXT: // postselect on |0>: (none)
// CHECK-NEXT: qubit[1] data;
// CHECK-NEXT: x data[0];
// CHECK: // -----
// CHECK-NEXT: OPENQASM 3.0;
// CHECK-NEXT: include "stdgates.inc";
// CHECK-NEXT: // output, lowest bit first: data[0]
// CHECK-NEXT: // postselect on |0>: (none)
// CHECK-NEXT: qubit[1] data;
// CHECK-NEXT: h data[0];

circuit.circuit @one {
  %d = circuit.input : !circuit.reg<1>
  circuit.x %d[0] : !circuit.reg<1>
  circuit.output %d[0] : !circuit.reg<1>
}
circuit.circuit @two {
  %d = circuit.input : !circuit.reg<1>
  circuit.h %d[0] : !circuit.reg<1>
  circuit.output %d[0] : !circuit.reg<1>
}
