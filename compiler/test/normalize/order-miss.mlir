// A known miss of the termination order (tests/ledger/termination_order_misses.tsv): the exponential split of
// (-1)^(((i·i + i + N) mod 2) + j) does not lower the order. The order is a development advisory of the program's
// reduction: by default the miss is counted (the statistic order-misses, and a line of the trace naming the rule) and
// the program normalizes to the normal form a build without assertions gives; enforce-termination-order makes the miss
// the internal error naming the rule. Only with assertions, where the order is checked; when the order is repaired for
// this program, its ledger row goes and this test takes another row's program.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize | FileCheck %s
// RUN: marble-opt %s --marble-unfold --marble-normalize=fork-check=false --mlir-pass-statistics -debug-only=marble-normalize -o /dev/null 2>&1 | FileCheck %s --check-prefix=COUNTED
// RUN: not marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true 2>&1 | FileCheck %s --check-prefix=ENFORCED

// CHECK:      #f = #marble.scalar<"(-1) ^ ($i * $i + $i) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"(-1) ^ $j * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"(-1) ^ N">
// CHECK:        %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:   %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:   %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:   %3 = marble.matmul %0, %1, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:   %4 = marble.scale (#f3) %3 : !m
// CHECK-NEXT:   marble.return %4 : !m
// COUNTED: rule `exponential split`: t0 -> t1
// COUNTED: order: [t0] = {{.*}}, [t1] = {{.*}}, not below
// COUNTED-NEXT: order: a miss at the rule `exponential split`, counted (enforce-termination-order makes it an error)
// COUNTED: (S) {{ *}}{{[1-9][0-9]*}} order-misses
// ENFORCED: order-miss.mlir:{{[0-9]+}}:{{[0-9]+}}: error: error.internal: MARBLE found a compiler fault during checking the termination order.
// ENFORCED-SAME: the rule `exponential split` did not decrease the termination order: [t0] = {{.*}}, [t1] = {{.*}}; the terms
// ENFORCED-NEXT: Your program is not at fault. Please report the smallest program that still shows the fault, its imports, and this diagnostic.
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ((($i * $i + $i + N) mod 2) + $j)">) : !m
    marble.return %0 : !m
  }
}
