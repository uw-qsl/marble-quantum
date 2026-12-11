// The rule `sum narrowing` alone, with no strategy: where it fires (its first factor does not read k), and where
// it does not (both read k), each output checked whole. The two programs, as marble source:
// param N >= 1
// sum k : Range 2. [| [i <= j] | i, j : Range N |] @ [| [i + k <= j] | i, j : Range N |]
// and
// param N >= 1
// sum k : Range 2. [| [i + k <= j] | i, j : Range N |] @ [| [i <= j + k] | i, j : Range N |]
// A matrix rule takes irreducible operands, so every operand here is one.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="sum narrowing"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.sum "k" : !marble.shape<["2"]> {
      %2 = marble.comp "i", "j" (#marble.scalar<"[$i + $k <= $j]">) : !m
      %3 = marble.matmul %0, %2 : (!m, !m) -> !m
      marble.yield %3 : !m
    } : !m
    marble.return %1 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "k" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i + $k <= $j]">) : !m
      %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j + $k]">) : !m
      %3 = marble.matmul %1, %2 : (!m, !m) -> !m
      marble.yield %3 : !m
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i + $k <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.sum "k" : !marble.shape<["2"]> {
// CHECK-NEXT:       %3 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:       marble.yield %3 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i + $k <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j + $k]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.sum "k" : !marble.shape<["2"]> {
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       %2 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:       %3 = marble.matmul %1, %2 : (!m, !m) -> !m
// CHECK-NEXT:       marble.yield %3 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
