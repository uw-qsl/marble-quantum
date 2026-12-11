// W9: selector pushing on dsum, then pinned-sum collapse, whose copy of vel[a] reads vel[y0], the column's pin, the
// innermost subformula around it reading the columns only: one map, [x = B(y)].
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3", "2^n"], ["3", "2^n"]>
!m1 = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    marble.table @vel : index ["3"] = ["1", "2", "3"]
    %0 = marble.dsum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j + @vel[$a]) mod 2 ^ n]">) : !m1
      marble.yield %1 : !m1
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["3", "2 ^ n"], ["3", "2 ^ n"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x1.1 == $y1.1] * [$x1.2 == ($y1.2 + @vel[$y1.1]) mod 2 ^ n]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "n >= 1" {
// CHECK-NEXT:     marble.table @vel : index ["3"] = ["1", "2", "3"]
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
