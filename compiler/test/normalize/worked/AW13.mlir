// AW13: pins on both sides, the copy in a comparison. Expected:
// (I₂ ⊗ ⟦[x ≤ k] | x : Range 2, k : Range 3⟧) @ ⟦[k.1 = y.1]·[k.2 = y.2 + y.1]⟧, 5 operations.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "2"], ["2", "2"]>
!m1 = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j + $a]">) : !m1
      marble.yield %1 : !m1
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2"], ["3"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "2"], ["2", "3"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "3"], ["2", "2"]>
// CHECK-NEXT: !m4 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x1 == $y1]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$x1 <= $y1]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$x1.1 == $y1.1] * [$x1.2 == $y1.2 + $y1.1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "x1", "y1" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "x1", "y1" (#f2) : !m3
// CHECK-NEXT:     %4 = marble.matmul %2, %3 : (!m2, !m3) -> !m4
// CHECK-NEXT:     marble.return %4 : !m4
// CHECK-NEXT:   }
// CHECK-NEXT: }
