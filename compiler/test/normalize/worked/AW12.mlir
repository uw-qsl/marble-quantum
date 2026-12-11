// AW12: pins on both sides, the copy inside a pin: one map. Expected: ⟦[x.1 = y.1]·[x.2 = (y.2 + y.1) mod 4]⟧.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2", "4"], ["2", "4"]>
!m1 = !marble.matrix<["4"], ["4"]>
module {
  marble.program "" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j + $a) mod 4]">) : !m1
      marble.yield %1 : !m1
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2", "4"], ["2", "4"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x1.1 == $y1.1] * [$x1.2 == ($y1.2 + $y1.1) mod 4]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
