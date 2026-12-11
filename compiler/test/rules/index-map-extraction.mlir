// The rule `index-map extraction` alone, with no strategy: where it fires (the row part i·i + 1, not bare), and where
// it does not (every row part bare: an axis times a number plus closed formulas, 2 i + 1 among them, which a map
// x ↦ 2 x + 1 reads no simpler matrix of), each output checked whole. The programs, as marble source:
// param N >= 1
// [| phase((i * i + 1) * j, N) | i, j : Range N |]
// [| phase(i * j, N) | i, j : Range N |]
// [| phase((2 * i + 1) * j, N) | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="index-map extraction"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(($i * $i + 1) * $j, N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, N)">) : !m
    marble.return %0 : !m
  }
}

// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase((2 * $i + 1) * $j, N)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK-NEXT: !m1 = !marble.matrix<["(N - 1) ^ 2 + 1"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"phase(($i + 1) * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"phase($i * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"phase((2 * $i + 1) * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
