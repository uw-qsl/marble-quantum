// A program prints and parses back to the same text, in the custom form and in the generic form
// formulas are read as written, with no domain.
// RUN: marble-opt %s | marble-opt | FileCheck %s
// RUN: marble-opt %s --mlir-print-op-generic | marble-opt | FileCheck %s

// CHECK: marble.program "N >= 1, n >= 1"
// CHECK: marble.const @c
// CHECK: marble.table @vel : index ["3"] = ["1", "-1", "0"]
// CHECK: marble.table @w : scalar ["3"] = ["0.5", "1", "im"]
// CHECK: marble.comp "x", "y" (#f
// CHECK: marble.sum "k" : !marble.shape<["N"]>
// CHECK: marble.yield
// CHECK: marble.dsum "t" : !marble.shape<["3"]>
// CHECK: marble.add
// CHECK: marble.matmul
// CHECK: marble.kron
// CHECK: marble.scale
// CHECK: marble.adjoint
// CHECK: marble.transpose
// CHECK: marble.return
module {
  marble.program "N >= 1, n >= 1" {
    marble.const @c
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["0.5", "1", "im"]
    %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y] * @c">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.sum "k" : !marble.shape<["N"]> {
      %2 = marble.comp "x", "y" (#marble.scalar<"[$x == $k] * [$y == $k]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %2 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %3 = marble.dsum "t" : !marble.shape<["3"]> {
      %4 = marble.comp "x", "y" (#marble.scalar<"@w{$t} * @vel[$t]">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      marble.yield %4 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    } : !marble.matrix<["3", "2 ^ n"], ["3", "2 ^ n"]>
    %5 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %6 = marble.matmul %5, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %7 = marble.kron %6, %3 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["3", "2 ^ n"], ["3", "2 ^ n"]>) -> !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]>
    %8 = marble.scale (#marble.scalar<"exp(im * pi / 4)">) %7 : !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]>
    %9 = marble.adjoint %8 : !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]> -> !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]>
    %10 = marble.transpose %9 : !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]> -> !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]>
    marble.return %10 : !marble.matrix<["N", "3", "2 ^ n"], ["N", "3", "2 ^ n"]>
  }
}
