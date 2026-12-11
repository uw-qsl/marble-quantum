// Entry sum on 2 - [j <= i]: the subtracted summand is -1 * [...], as large as the body; the measure's
// summands decrease (the corpus sweep in a dev build). (1 - [j <= i] is one bracket, [i < j]: complement-bracket.mlir.)
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 - [$j <= $i]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: #f2 = #marble.scalar<"[$j <= $i]">
// CHECK-NEXT: #f3 = #marble.scalar<"-1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "n >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.scale (#f3) %2 : !m
// CHECK-NEXT:     %4 = marble.add %1, %3 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
