// The rule `entry sum` alone, with no strategy: where it fires (a sum of two; a mixed body, its
// one-sided summands grouped by side), and where it does not (no sum; a body that is not mixed), each output checked
// whole. The programs, as marble source:
// param N >= 1
// [| i + j | i, j : Range N |]
// and
// param N >= 1
// [| i * j | i, j : Range N |]
// and
// param N >= 1
// [| i * j + i + 2 + j + i * i | i, j : Range N |]
// and
// param N >= 1
// [| i + i * i + 3 | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="entry sum"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + $i + 2 + $j + $i * $i">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $i * $i + 3">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i">
// CHECK-NEXT: #f1 = #marble.scalar<"$j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.add %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i * $j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i * $j">
// CHECK-NEXT: #f1 = #marble.scalar<"$i + $i * $i">
// CHECK-NEXT: #f2 = #marble.scalar<"2">
// CHECK-NEXT: #f3 = #marble.scalar<"$j">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %4 = marble.add %0, %1, %2, %3 : (!m, !m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i + $i * $i + 3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
