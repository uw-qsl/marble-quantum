// The rule `Kronecker split` alone, with no strategy: where it fires (the axes in two components), and where
// it does not (one component), each output checked whole. The two programs, as marble source:
// param N >= 1
// [| [i.1 == j.1] * [i.2 <= j.2] | i, j : Range 2 * Range N |]
// and
// param N >= 1
// [| [i.1 + i.2 <= j.1 + j.2] | i, j : Range 2 * Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="Kronecker split"' | FileCheck %s

!m = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 <= $j.2]">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 + $i.2 <= $j.1 + $j.2]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i.1 + $i.2 <= $j.1 + $j.2]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
