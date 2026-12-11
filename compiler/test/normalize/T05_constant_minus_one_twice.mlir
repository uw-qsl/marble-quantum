// Constant extraction of -1 from two subtracted pins, each written as written ([i - j == 1]; every reader reads it
// solved for the rows, the map [i == 1 + j]: isolatedPin). A rule writes the factors as they read, the
// equations not solved: solving moves terms across them, and the termination order's mixed weight rises.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$i - $j == 1] - [$j - $i == 1]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i - $j == 1]">
// CHECK-NEXT: #f3 = #marble.scalar<"-1">
// CHECK-NEXT: #f4 = #marble.scalar<"[$j - $i == 1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.scale (#f3) %2 : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f4) : !m
// CHECK-NEXT:     %5 = marble.scale (#f3) %4 : !m
// CHECK-NEXT:     %6 = marble.add %1, %3, %5 : (!m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %6 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
