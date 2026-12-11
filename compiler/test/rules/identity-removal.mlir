// The rule `identity removal` alone, with no strategy: where it fires (I @ A, and I written as a
// ⊗ of identities, its normal form), and where it does not (no I), each output checked whole. The programs, as
// marble source:
// param N >= 1
// [| [i == j] | i, j : Range N |] @ [| [i <= j] | i, j : Range N |]
// and
// param N >= 1
// [| [i <= j] | i, j : Range N |] @ [| [i < j] | i, j : Range N |]
// and
// param N >= 1
// ([| [i == j] | i, j : Range 2 |] kron [| [i == j] | i, j : Range N |]) @ [| [i.1 * j.2 <= i.2 * j.1] | i, j : Range 2 * Range N |]
// A matrix rule takes irreducible operands, so every operand here is one.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="identity removal"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %2 = marble.matmul %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.matmul %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
// -----
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["N"], ["N"]>
!m2 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m1
    %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
    %3 = marble.comp "i", "j" (#marble.scalar<"[$i.1 * $j.2 <= $i.2 * $j.1]">) : !m2
    %4 = marble.matmul %2, %3 : (!m2, !m2) -> !m2
    marble.return %4 : !m2
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i.1 * $j.2 <= $i.2 * $j.1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
