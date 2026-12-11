// W3: the exponent of (-1) is not a sum, so no exponential split.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ parity($i & $j) / sqrt(2 ^ n)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ parity($i & $j)">
// CHECK-NEXT: #f1 = #marble.scalar<"1 / sqrt(2 ^ n)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "n >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
