// The counts of the termination order's check on order-enforced.mlir's program, whose reduction the order never
// misses, with the order enforced: no miss counted, and the check did its comparisons (their work is not 0). Only
// with assertions, where the order is checked and the pass's statistics are printed.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' --mlir-pass-statistics -o /dev/null 2>&1 | FileCheck %s

// CHECK: (S) {{ *}}0 order-misses
// CHECK: (S) {{ *}}{{[1-9][0-9]*}} order-steps
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"3 * [$i == $j] + $i * [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
