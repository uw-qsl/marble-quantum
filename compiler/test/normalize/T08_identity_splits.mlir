// The identity on a product splits into identities, with no Pi (W10's I kron I kron I).
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "3"], ["2", "3"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "3"], ["2", "3"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
