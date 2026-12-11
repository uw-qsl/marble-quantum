// AW25: interchange inside a chain of three, with no refusal by the order. Expected: (U₂ @ U₂ @ U₂) ⊗ (L₂ @ L₂ @ L₂).
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.kron %0, %1 : (!m, !m) -> !m1
    %3 = marble.matmul %2, %2, %2 : (!m1, !m1, !m1) -> !m1
    marble.return %3 : !m1
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.matmul %0, %0, %0 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %3 = marble.matmul %2, %2, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %4 = marble.kron %1, %3 : (!m, !m) -> !m1
// CHECK-NEXT:     marble.return %4 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
