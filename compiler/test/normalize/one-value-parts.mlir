// One-value parts: v div N on Range N has the one value 0 on the scope, so its
// canonical form is 0 and [v div N < w] is [0 < w], scale extraction's J @ D, not index-map extraction's map of one
// value ⟦[v div N = k] | k : Range 1⟧ @ ⟦[k < w]⟧.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s --implicit-check-not=div

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "v", "w" (#marble.scalar<"[$v div N < $w]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"[0 < $w] * [$v == $w]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "v", "w" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "v", "w" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
