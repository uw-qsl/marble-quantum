// A comprehension's row named as a family's variable elsewhere in the program is renamed apart before normalization
// (Transfer.h's renameApart): (Σ_i X) @ C brings C under Σ_i, where the rules and the termination order read a family's
// index by its name; unrenamed, the termination order would read a row as the family's index.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// CHECK: marble.program
// CHECK-NOT: marble.comp "i",
// CHECK: marble.comp "i_1", "j"
// CHECK: marble.return
!m = !marble.matrix<["2"], ["2"]>
marble.program "" {
  %0 = marble.sum "i" : !marble.shape<["3"]> {
    %1 = marble.comp "a", "b" (#marble.scalar<"($i + 1) * [$a == $b] + $a">) : !m
    marble.yield %1 : !m
  } : !m
  %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($j + 1) + $i">) : !m
  %3 = marble.matmul %0, %2 : (!m, !m) -> !m
  marble.return %3 : !m
}
