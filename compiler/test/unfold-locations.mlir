// --marble-unfold keeps the locations: each operation it builds has the location of the
// operation it rewrites, a call-site location (a definition's construct and the chain of its uses) included. Input and
// output are printed with their locations inline (--mlir-print-local-scope); the adjoint and the transpose are pushed
// to the comprehensions, which keep theirs, as does each operation of a sum's body and the program's return.
// RUN: marble-opt %s --marble-unfold --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s
// The adjoint at 4:1 and the transpose at 4:5 are pushed down to the comprehension at 3:1, whose swapped and conjugated
// copies are built at the comprehension's location, not theirs.

// CHECK-NOT: marble.adjoint
// CHECK-NOT: marble.transpose
// CHECK: marble.comp "i", "j" (<"$i + im * $j">) : <["N"], ["N"]> loc("p.mb":3:1)
// CHECK-NEXT: marble.comp "j", "i" (<"$i + im * $j">) : <["N"], ["N"]> loc("p.mb":3:1)
// CHECK-NEXT: marble.comp "j", "i" (<"$i + -im * $j">) : <["N"], ["N"]> loc("p.mb":3:1)
// CHECK-NEXT: marble.add {{.*}} loc("p.mb":5:1)
// CHECK-NEXT: marble.scale (<"2">) {{.*}} loc(callsite("lib.mb":2:3 at "p.mb":6:1))
// CHECK-NEXT: marble.sum "k" : !marble.shape<["2"]> {
// CHECK-NEXT: marble.matmul {{.*}} loc("p.mb":8:3)
// CHECK-NEXT: marble.yield {{.*}} loc("p.mb":7:1)
// CHECK-NEXT: } : <["N"], ["N"]> loc("p.mb":7:1)
// CHECK-NEXT: marble.return {{.*}} loc("p.mb":9:1)
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + im * $j">) : !marble.matrix<["N"], ["N"]> loc("p.mb":3:1)
    %1 = marble.adjoint %0 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]> loc("p.mb":4:1)
    %2 = marble.transpose %0 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]> loc("p.mb":4:5)
    %3 = marble.add %1, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]> loc("p.mb":5:1)
    %4 = marble.scale (#marble.scalar<"2">) %3 : !marble.matrix<["N"], ["N"]> loc(callsite("lib.mb":2:3 at "p.mb":6:1))
    %5 = marble.sum "k" : !marble.shape<["2"]> {
      %6 = marble.matmul %4, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]> loc("p.mb":8:3)
      marble.yield %6 : !marble.matrix<["N"], ["N"]> loc("p.mb":7:1)
    } : !marble.matrix<["N"], ["N"]> loc("p.mb":7:1)
    marble.return %5 : !marble.matrix<["N"], ["N"]> loc("p.mb":9:1)
  }
}
