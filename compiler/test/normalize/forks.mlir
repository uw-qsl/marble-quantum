// The fork check takes every term the strategy reaches, the term an operation's operands make once
// they are normal among them (a chain of operands just normalized, where scale floating applies, and a Σ
// over such a chain, were never forked, and an interchange fork hid there). The trace names each
// term forked and its applications.
// REQUIRES: asserts
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true -debug-only=marble-normalize -o /dev/null 2>&1 | FileCheck %s

// (2·D) @ T, its first operand made by constant extraction: floating applies there.
// CHECK-DAG: fork check: t5 = ((2)·⟦[$i == $j] | i:[N], j:[N]⟧ @ ⟦[$i <= $j] | i:[N], j:[N]⟧), 1 applications
// CHECK-DAG: fork check: t2 = (⟦2 * [$i == $j] | i:[N], j:[N]⟧ @ ⟦[$i <= $j] | i:[N], j:[N]⟧), 0 applications
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %2 = marble.matmul %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}

// -----

// Σa. (⟦[a = i]⟧ @ D), the chain its operand made by scale extraction, and the Σ over it.
// CHECK-DAG: fork check: t7 = ((⟦[$a == $i] * [$i == $j] | i:[2], j:[2]⟧ @ ⟦1 | i:[2], j:[2]⟧) @ ⟦($a + 1) * [$i == $j] | i:[2], j:[2]⟧), 0 applications
// CHECK-DAG: fork check: t8 = Σ a:[2]. ((⟦[$a == $i] * [$i == $j] | i:[2], j:[2]⟧ @ ⟦1 | i:[2], j:[2]⟧) @ ⟦($a + 1) * [$i == $j] | i:[2], j:[2]⟧), 0 applications
!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$a == $i]">) : !m
      %2 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i == $j]">) : !m
      %3 = marble.matmul %1, %2 : (!m, !m) -> !m
      marble.yield %3 : !m
    } : !m
    marble.return %0 : !m
  }
}
