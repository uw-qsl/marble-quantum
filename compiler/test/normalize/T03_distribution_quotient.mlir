// Distribution of a mixed sum standing in a quotient, read as a product.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(1 - 2 * [$i == 1] * [$j == 1]) / sqrt(2)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"1 / sqrt(2)">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i == 1] * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"[$j == 1] * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"-2 * (1 / sqrt(2))">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %4 = marble.matmul %2, %0, %3 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %5 = marble.scale (#f4) %4 : !m
// CHECK-NEXT:     %6 = marble.add %1, %5 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %6 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
