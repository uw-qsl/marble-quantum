// A permutation out of the shapes' order is normal: the Kronecker split would make it its own Pi again.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.2] * [$i.2 == $j.1]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i.1 == $j.2] * [$i.2 == $j.1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
