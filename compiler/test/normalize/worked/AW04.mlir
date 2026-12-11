// AW4: a closed subformula naming an axis. Expected: D_x ⊗ U, 3 operations.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a - $j + $j) * [$i <= $j]">) : !m1
      marble.yield %1 : !m1
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"$x1 * [$x1 == $y1]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$x1 <= $y1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "x1", "y1" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
