// AW5: x − x inside an index part; the moved bracket names only what it reads. Expected:
// ⟦[x ≤ k] | x : Range N, k : Range((N − 1)² + 1)⟧ @ ⟦[k = y·y] | k, y⟧. A part 2·y is bare, an axis times a
// number: no map is extracted of it.
// The output is the expected form (asRead's zeros left out).
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i + $j - $j <= $j * $j]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK-NEXT: !m1 = !marble.matrix<["(N - 1) ^ 2 + 1"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j * $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
