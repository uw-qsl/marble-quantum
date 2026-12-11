// Weights on two axes: a diagonal on both, split into d kron d, then J.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3", "3"], ["3", "3"]>
module {
  marble.program "" {
    marble.table @w : scalar ["3"] = ["1", "2", "3"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@w{$i.1} * @w{$i.2}">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m1 = !marble.matrix<["3", "3"], ["3", "3"]>
// CHECK-NEXT: #f = #marble.scalar<"@w{$i} * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     marble.table @w : scalar ["3"] = ["1", "2", "3"]
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.kron %0, %0 : (!m, !m) -> !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %3 = marble.matmul %1, %2 : (!m1, !m1) -> !m1
// CHECK-NEXT:     marble.return %3 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
