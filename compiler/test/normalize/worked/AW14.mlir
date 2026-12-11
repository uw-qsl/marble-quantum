// AW14: entry sum's groups, in the order of their first summands. Expected:
// D_x @ J @ D_y + D_{x + x·x} @ J + 2·J + J @ D_y.
// Equal to the expected form up to ≈: (J @ D_y) is shared, and @ is read up to its nesting.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + $i + 2 + $j + $i * $i">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"($i + $i * $i) * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.matmul %1, %2 : (!m, !m) -> !m
// CHECK-NEXT:     %4 = marble.matmul %0, %3 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %6 = marble.matmul %5, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %7 = marble.scale (#f4) %1 : !m
// CHECK-NEXT:     %8 = marble.add %4, %6, %7, %3 : (!m, !m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %8 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
