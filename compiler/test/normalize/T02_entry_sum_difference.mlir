// Entry sum on a difference of two pins.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N + 1"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] - [$i == $j + 1]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N + 1"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j + 1]">
// CHECK-NEXT: #f2 = #marble.scalar<"-1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.scale (#f2) %1 : !m
// CHECK-NEXT:     %3 = marble.add %0, %2 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %3 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
