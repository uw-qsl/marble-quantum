// AW16: distribution before scale extraction. Expected: D_{x+1} @ L + D_{(x+1)·x} @ J.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * ([$i < $j] + $i)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + 1) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"($i + 1) * $i * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.matmul %3, %4 : (!m, !m) -> !m
// CHECK-NEXT:     %6 = marble.add %2, %5 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %6 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
