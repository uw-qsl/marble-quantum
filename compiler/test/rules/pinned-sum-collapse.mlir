// The rule `pinned-sum collapse` alone, with no strategy: where it fires (k pinned to i; t pinned
// from both sides, each occurrence taking the pin of the innermost subformula around it that reads an axis), and where
// it does not (no pin), each output checked whole. The programs, as marble source:
// param N >= 1
// [| sum k : Range N. [k == i] * (k + j) | i, j : Range N |]
// and
// param N >= 1
// [| sum k : Range N. [k <= i] * (k + j) | i, j : Range N |]
// and
// param N >= 1
// [| sum t : Range N. [i == t] * [t == j] * [i + 1 == (j + t) mod N] * [(i + t) mod N < j] | i, j : Range N |]
// (the bracket the collapse leaves, [i + 1 == (j + j) mod N], is written solved for i, the mod as written: SolvedPin.cpp)
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="pinned-sum collapse"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 == $i] * ($1 + $j)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 <= $i] * ($1 + $j)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 == $j] * [$i + 1 == ($j + $1) mod N] * [($i + $1) mod N < $j]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i + $j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"sum $1 : Range N. [$1 <= $i] * ($1 + $j)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * [$i == (($j + $j) mod N) - 1] * [($i + $i) mod N < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
