// The circuit dialect: registers, gates with controls on |1⟩ and on |0⟩ (neg), exact angles,
// temporaries, the AND and its uncompute, and postselection print, parse and print again to the same text, in two
// processes; angles are read through the exact expressions' normal forms, a built-in defined value's call too (the Z_N
// transform's rotation).
// RUN: marble-opt %s > %t.first
// RUN: marble-opt %t.first > %t.second
// RUN: diff %t.first %t.second
// RUN: FileCheck %s < %t.first

// CHECK-LABEL: circuit.circuit @rank_one
// CHECK: %[[X:.*]] = circuit.input : <2>
// CHECK: %[[S:.*]] = circuit.alloc : <1>
// CHECK: %[[T:.*]] = circuit.alloc temporary : <1>
// CHECK: circuit.and %[[T]][0] ctrl(%[[X]][0], neg %[[X]][1]) : !circuit.reg<1>, !circuit.reg<2>, !circuit.reg<2>
// CHECK: circuit.ry %[[S]][0] ctrl(%[[T]][0]) angle "pi - 2 * arccos(1/7 * sqrt(14))" : !circuit.reg<1>, !circuit.reg<1>
// CHECK: circuit.ry %[[S]][0] angle "2 * arccos(sqrt(1 - 1 / (4 * fourier_success(5))))" : !circuit.reg<1>
// CHECK: circuit.p %[[X]][1] angle "1/4 * pi" : !circuit.reg<2>
// CHECK: circuit.gphase angle "pi"
// CHECK: circuit.unand %[[T]][0] ctrl(%[[X]][0], neg %[[X]][1])
// CHECK: circuit.free %[[T]]
// CHECK: circuit.swap %[[X]][0], %[[X]][1] : !circuit.reg<2>, !circuit.reg<2>
// CHECK: circuit.postselect %[[S]]
// CHECK: circuit.output %[[X]][0], %[[X]][1] : !circuit.reg<2>, !circuit.reg<2>
circuit.circuit @rank_one {
  %x = circuit.input : !circuit.reg<2>
  %s = circuit.alloc : !circuit.reg<1>
  %t = circuit.alloc temporary : !circuit.reg<1>
  circuit.h %x[0] : !circuit.reg<2>
  circuit.and %t[0] ctrl(%x[0], neg %x[1]) : !circuit.reg<1>, !circuit.reg<2>, !circuit.reg<2>
  circuit.ry %s[0] ctrl(%t[0]) angle "2 * arccos(sqrt(5/7))" : !circuit.reg<1>, !circuit.reg<1>
  circuit.ry %s[0] angle "2 * arccos(sqrt(1 - 1 / (4 * fourier_success(5))))" : !circuit.reg<1>
  circuit.p %x[1] angle "pi / 4" : !circuit.reg<2>
  circuit.gphase angle "pi"
  circuit.unand %t[0] ctrl(%x[0], neg %x[1]) : !circuit.reg<1>, !circuit.reg<2>, !circuit.reg<2>
  circuit.free %t : !circuit.reg<1>
  circuit.swap %x[0], %x[1] : !circuit.reg<2>, !circuit.reg<2>
  circuit.postselect %s : !circuit.reg<1>
  circuit.output %x[0], %x[1] : !circuit.reg<2>, !circuit.reg<2>
}
