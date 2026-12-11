// AW7: a bracket on tuples; a diagonal whose scale splits. Expected: D_w ⊗ I_N.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3", "N"], ["3", "N"]>
module {
  marble.program "N >= 1" {
    marble.table @w : scalar ["3"] = ["0.3", "-0.8", "0.1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i.1, $i.2) == ($j.1, $j.2)] * @w{$i.1}">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["3", "N"], ["3", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * @w{$i}">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     marble.table @w : scalar ["3"] = ["0.3", "-0.8", "0.1"]
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
