// Sum narrowing's ⊕x:σ. A → I_σ ⊗ A, A not reading x: I_σ is Build::identity's, the normal form of
// the ⊗ of one-axis identities ⟦[x == y]⟧ in the shape's order: one for Range 2, two for
// Range 2 * Range 3; and Unit's ⟦1⟧ never arises, a family's shape having an axis. Each output checked whole. The
// programs, as marble source:
// param N >= 1
// dsum a : Range 2. [| [i <= j] | i, j : Range N |]
// and
// param N >= 1
// dsum a : Range 2 * Range 3. [| [i <= j] | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="sum narrowing"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
      marble.yield %1 : !m
    } : !m1
    marble.return %0 : !m1
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["2", "3", "N"], ["2", "3", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2", "3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
      marble.yield %1 : !m
    } : !m1
    marble.return %0 : !m1
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x == $y]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "3", "N"], ["2", "3", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x == $y]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "x", "y" (#f) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f1) : !m2
// CHECK-NEXT:     %3 = marble.kron %0, %1, %2 : (!m, !m1, !m2) -> !m3
// CHECK-NEXT:     marble.return %3 : !m3
// CHECK-NEXT:   }
// CHECK-NEXT: }
