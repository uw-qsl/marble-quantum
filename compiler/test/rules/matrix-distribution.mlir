// The rule `matrix distribution` alone, with no strategy: where it fires ((A + B) @ C), and where
// it does not (no sum), each output checked whole. The two programs, as marble source:
// param N >= 1
// ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |]) @ [| [j <= i] | i, j : Range N |]
// and
// param N >= 1
// [| [i <= j] | i, j : Range N |] @ [| [j <= i] | i, j : Range N |]
// A matrix rule takes irreducible operands, so every operand here is one.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="matrix distribution"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    %3 = marble.comp "i", "j" (#marble.scalar<"[$j <= $i]">) : !m
    %4 = marble.matmul %2, %3 : (!m, !m) -> !m
    marble.return %4 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$j <= $i]">) : !m
    %2 = marble.matmul %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$j <= $i]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.matmul %3, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.add %2, %4 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %5 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$j <= $i]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
