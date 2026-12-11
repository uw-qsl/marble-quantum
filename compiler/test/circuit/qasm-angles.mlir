// Angles (Circuit/QasmAngle.h): each reduced exactly into its period's range, a
// rotation's (4π) into (−2π, 2π], a phase's (2π) into [0, 2π); a rational multiple of π exactly, π first; any other
// angle as its correctly rounded double, its exact form in a comment where it is short; a negative rotation as its
// magnitude between two Paulis; a rotation by 2π as −I (gphase(pi), a Z on the control under one). No const, no
// integer division, no function call: a reader by OpenQASM 3's rules and one in doubles agree.
// RUN: marble-translate %s --circuit-to-qasm | FileCheck %s

// CHECK: qubit[2] data;
// 5π/2 is −3π/2 mod 4π: X·Ry(3π/2)·X
// CHECK-NEXT: x data[0];
// CHECK-NEXT: ry(pi*3/2) data[0];
// CHECK-NEXT: x data[0];
// a rotation by 2π is −I, under a control a Z on the control
// CHECK-NEXT: gphase(pi);
// CHECK-NEXT: z data[1];
// −π/4 as a phase is 7π/4
// CHECK-NEXT: p(pi*7/4) data[0];
// −arccos(1/3): X·Ry(arccos(1/3))·X; 2·arccos(1/3) + 4π is 2·arccos(1/3)
// CHECK-NEXT: x data[0];
// CHECK-NEXT: ry(1.2309594173407747) data[0]; // arccos(1/3)
// CHECK-NEXT: x data[0];
// CHECK-NEXT: ry(2.4619188346815495) data[0]; // 2 * arccos(1/3)
// max(1, e^(10^−400)) is within half an ulp of 1, whose double it is: written, its order not needed
// CHECK-NEXT: ry(1.0) data[0];
// an exact form past kQasmCommentChars is left to the report (here a negative one, between two Paulis)
// CHECK-NEXT: x data[0];
// CHECK-NEXT: ry(0.911433823791138) data[0];{{$}}
// CHECK-NEXT: x data[0];
// a turn decided only past the first precision: 10^20·(arccos(1/3) − 2·arccos(√(2/3))) + 1 is 1,
// its first ball some 10^20·2^−64 wide; and a phase of 2^60 turns' order, past a double's integers, reduced exactly
// CHECK-NEXT: ry(1.0) data[0];{{$}}
// CHECK-NEXT: p(0.549771833197923) data[0]; // 1152921504606846976 * arccos(1/3) - 451745257912040746 * pi
// CHECK-NOT: const
// CHECK-NOT: sqrt
// CHECK-NOT: arccos(

circuit.circuit @angles {
  %d = circuit.input : !circuit.reg<2>
  circuit.ry %d[0] angle "5 * pi / 2" : !circuit.reg<2>
  circuit.rz %d[0] angle "2 * pi" : !circuit.reg<2>
  circuit.rz %d[0] ctrl(%d[1]) angle "2 * pi" : !circuit.reg<2>, !circuit.reg<2>
  circuit.p %d[0] angle "-pi / 4" : !circuit.reg<2>
  circuit.ry %d[0] angle "-arccos(1/3)" : !circuit.reg<2>
  circuit.ry %d[0] angle "2 * arccos(1/3) + 4 * pi" : !circuit.reg<2>
  circuit.ry %d[0] angle "max(1, exp(1 / 10^400))" : !circuit.reg<2>
  circuit.ry %d[0] angle "arccos(1/3) + arccos(1/5) + arccos(1/7) + arccos(1/11) + arccos(1/13) + arccos(1/17) - 3 * pi" : !circuit.reg<2>
  circuit.ry %d[0] angle "10^20 * (arccos(1/3) - 2 * arccos(sqrt(2/3))) + 1" : !circuit.reg<2>
  circuit.p %d[0] angle "2^60 * arccos(1/3)" : !circuit.reg<2>
  circuit.output %d[0], %d[1] : !circuit.reg<2>, !circuit.reg<2>
}
