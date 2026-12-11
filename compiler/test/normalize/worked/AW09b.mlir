// AW9 (b): interchange and identity removal. Expected: I₂ ⊗ (U @ U).
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["N"], ["N"]>
!m2 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m1
    %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
    %3 = marble.matmul %2, %2 : (!m2, !m2) -> !m2
    marble.return %3 : !m2
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %1, %1 : (!m1, !m1) -> !m1
// CHECK-NEXT:     %3 = marble.kron %0, %2 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %3 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
