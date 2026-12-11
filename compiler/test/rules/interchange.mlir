// The rule `interchange` alone, with no strategy: where it fires (shapes align; through a ⊗
// shared as a factor of another, which aligns only read flat), and where it does not (the right is no
// kron), each output checked whole. The programs, as marble source:
// param N >= 1
// def K = [| [i <= j] | i, j : Range N |] kron [| [i < j] | i, j : Range N |]
// K @ K
// and
// param N >= 1
// ([| [i <= j] | i, j : Range N |] kron [| [i < j] | i, j : Range N |]) @ [| i.1 + j.2 | i, j : Range N * Range N |]
// and
// param N >= 1
// def AB = [| [i <= j] | i, j : Range 2 |] kron [| [i < j] | i, j : Range 2 |]
// def C = [| [i <= j] | i, j : Range N |]
// (AB kron C) @ ([| [i != j] | i, j : Range 2 |] kron [| [i.1 * j.2 <= i.2 * j.1] | i, j : Range 2 * Range N |]) + (AB kron [| [i == j] | i, j : Range N |])
// A matrix rule takes irreducible operands, so every operand here is one.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="interchange"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["N", "N"], ["N", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.kron %0, %1 : (!m, !m) -> !m1
    %3 = marble.matmul %2, %2 : (!m1, !m1) -> !m1
    marble.return %3 : !m1
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["N", "N"], ["N", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.kron %0, %1 : (!m, !m) -> !m1
    %3 = marble.comp "i", "j" (#marble.scalar<"$i.1 + $j.2">) : !m1
    %4 = marble.matmul %2, %3 : (!m1, !m1) -> !m1
    marble.return %4 : !m1
  }
}
// -----
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2"], ["2", "2"]>
!m2 = !marble.matrix<["N"], ["N"]>
!m3 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
!m4 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %2 = marble.kron %0, %1 : (!m, !m) -> !m1
    %3 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m2
    %4 = marble.kron %2, %3 : (!m1, !m2) -> !m3
    %5 = marble.comp "i", "j" (#marble.scalar<"[not $i == $j]">) : !m
    %6 = marble.comp "i", "j" (#marble.scalar<"[$i.1 * $j.2 <= $i.2 * $j.1]">) : !m4
    %7 = marble.kron %5, %6 : (!m, !m4) -> !m3
    %8 = marble.matmul %4, %7 : (!m3, !m3) -> !m3
    %9 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m2
    %10 = marble.kron %2, %9 : (!m1, !m2) -> !m3
    %11 = marble.add %8, %10 : (!m3, !m3) -> !m3
    marble.return %11 : !m3
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N", "N"], ["N", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.matmul %0, %0 : (!m, !m) -> !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %3 = marble.matmul %2, %2 : (!m, !m) -> !m
// CHECK-NEXT:     %4 = marble.kron %1, %3 : (!m, !m) -> !m1
// CHECK-NEXT:     marble.return %4 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N", "N"], ["N", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"$i.1 + $j.2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m) -> !m1
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m1
// CHECK-NEXT:     %4 = marble.matmul %2, %3 : (!m1, !m1) -> !m1
// CHECK-NEXT:     marble.return %4 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[not $i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"[$i.1 * $j.2 <= $i.2 * $j.1]">
// CHECK-NEXT: #f4 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f) : !m1
// CHECK-NEXT:     %5 = marble.kron %3, %4 : (!m, !m1) -> !m2
// CHECK-NEXT:     %6 = marble.comp "i", "j" (#f3) : !m2
// CHECK-NEXT:     %7 = marble.matmul %5, %6 : (!m2, !m2) -> !m2
// CHECK-NEXT:     %8 = marble.kron %2, %7 : (!m, !m2) -> !m3
// CHECK-NEXT:     %9 = marble.comp "i", "j" (#f4) : !m1
// CHECK-NEXT:     %10 = marble.kron %0, %3, %9 : (!m, !m, !m1) -> !m3
// CHECK-NEXT:     %11 = marble.add %8, %10 : (!m3, !m3) -> !m3
// CHECK-NEXT:     marble.return %11 : !m3
// CHECK-NEXT:   }
// CHECK-NEXT: }
