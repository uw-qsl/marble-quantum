// The rule `constant extraction` alone, with no strategy: where it fires (the closed factor 3), and
// where it does not (no closed factor; a factor reading only a family's index, which stays in the body),
// each output checked whole. The programs, as marble source:
// param N >= 1
// [| 3 * [i <= j] | i, j : Range N |]
// and
// param N >= 1
// [| (i + 1) * j | i, j : Range N |]
// and
// dsum a : Range 2. [| (a + 1) * [i <= j] | i, j : Range 3 |]
// Constant extraction waits for the entry sum's split, so the first body is no sum.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="constant extraction"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"3 * [$i <= $j]">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * $j">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["2", "3"], ["2", "3"]>
!m1 = !marble.matrix<["3"], ["3"]>
module {
  marble.program "" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i <= $j]">) : !m1
      marble.yield %1 : !m1
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + 1) * $j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "3"], ["2", "3"]>
// CHECK-NEXT: #f = #marble.scalar<"($a + 1) * [$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.dsum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       marble.yield %1 : !m
// CHECK-NEXT:     } : !m1
// CHECK-NEXT:     marble.return %0 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
