// Named application lifts a mixed sum even when reduction would use the inner-sum product first.
// Both results are checked whole. The programs, as MARBLE source:
// param N >= 1
// [| sum k : Range N. (i + j) * k | i, j : Range N |]
// and
// param N >= 1
// [| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="sum lifting"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $j) * $1">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $1) * ($1 + $j)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + $j) * $k1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.sum "k1" : !marble.shape<["N"]> {
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       marble.yield %1 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + $k1) * ($k1 + $j)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.sum "k1" : !marble.shape<["N"]> {
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       marble.yield %1 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
