// The termination order enforced on a program whose reduction it never misses: constant extraction takes the 3 out
// and entry sum splits the sum, each lowering the order, so enforce-termination-order changes nothing, the normal form
// the same text with it and without. In every build: without assertions the option is accepted and does nothing. The
// counts of the check (no miss, the order's work) are order-enforced-counts.mlir's, which needs assertions.
// RUN: marble-opt %s --marble-unfold --marble-normalize | FileCheck %s
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

// CHECK:      #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"3">
// CHECK-NEXT: #f2 = #marble.scalar<"$i * [$i == $j]">
// CHECK:        %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:   %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:   %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:   %3 = marble.add %1, %2 : (!m, !m) -> !m
// CHECK-NEXT:   marble.return %3 : !m
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"3 * [$i == $j] + $i * [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
