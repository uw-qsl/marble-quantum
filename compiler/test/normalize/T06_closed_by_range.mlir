// A bracket that range analysis decides 0 is closed: constant extraction writes it as its canonical form, 0,
// which reads nothing as written too (W05 in the corpus: the scale read $j).
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + N]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"0">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
