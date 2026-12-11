// The rule `inner-sum product` alone, with no strategy: where it fires (a factor of the row and one of the column), and where
// it does not (a factor reads both), each output checked whole. The two programs, as marble source:
// param N >= 1
// [| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]
// and
// param N >= 1
// [| sum k : Range N. (i + j + k) * k | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="inner-sum product"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $1) * ($1 + $j)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $j + $1) * $1">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i + $j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.matmul %0, %0 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"sum $1 : Range N. ($i + $j + $1) * $1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
