// AW1: a factor that cancels to 1. Expected: I.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i - $i + 1) * [$i == $j]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
