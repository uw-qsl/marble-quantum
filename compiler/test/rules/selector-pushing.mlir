// The rule `selector pushing` alone, with no strategy: where it fires (a product under the sum), and where
// it does not (I and a sum, no product: no case), each output checked whole. The two programs, as marble source:
// dsum a : Range 2. ([| [i <= j + a] | i, j : Range 2 |] @ [| [i < j] | i, j : Range 2 |])
// and
// dsum a : Range 2. ([| [i == j] | i, j : Range 2 |] kron ([| a + i | i, j : Range 2 |] + [| j | i, j : Range 2 |]))
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="selector pushing"' | FileCheck %s

!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %1 = marble.dsum "a" : !marble.shape<["2"]> {
      %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j + $a]">) : !m
      %3 = marble.matmul %2, %0 : (!m, !m) -> !m
      marble.yield %3 : !m
    } : !m1
    marble.return %1 : !m1
  }
}
// -----
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2", "2"], ["2", "2", "2"]>
!m2 = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"$j">) : !m
    %2 = marble.dsum "a" : !marble.shape<["2"]> {
      %3 = marble.comp "i", "j" (#marble.scalar<"$a + $i">) : !m
      %4 = marble.add %3, %1 : (!m, !m) -> !m
      %5 = marble.kron %0, %4 : (!m, !m) -> !m2
      marble.yield %5 : !m2
    } : !m1
    marble.return %2 : !m1
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j + $a]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.dsum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       %4 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       marble.yield %4 : !m
// CHECK-NEXT:     } : !m1
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.dsum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       marble.yield %1 : !m
// CHECK-NEXT:     } : !m1
// CHECK-NEXT:     %3 = marble.matmul %0, %2 : (!m1, !m1) -> !m1
// CHECK-NEXT:     marble.return %3 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "2", "2"], ["2", "2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"$j">
// CHECK-NEXT: #f2 = #marble.scalar<"$a + $i">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.dsum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:       %4 = marble.add %3, %1 : (!m, !m) -> !m
// CHECK-NEXT:       %5 = marble.kron %0, %4 : (!m, !m) -> !m1
// CHECK-NEXT:       marble.yield %5 : !m1
// CHECK-NEXT:     } : !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
