// AW6: a bracket on tuples; a permutation out of the shapes' order is normal. Expected: itself.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "3"], ["3", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i.1, $i.2) == ($j.2, $j.1)]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2", "3"], ["3", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[($i.1, $i.2) == ($j.2, $j.1)]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
