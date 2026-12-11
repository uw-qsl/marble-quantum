// A build reads what its match found and asks nothing again: the exponential split's groups, and
// index-map extraction's extents. Work is the steps of marble_math's meter (the pass statistic math-steps), never time: this
// program splits four exps and extracts a map from each side, and its work is 251 steps.
// The quotient rules ask whether their divisors are proved nonzero. A build that asks again raises
// the count, and this fails, as a build that recomputed the groups and the extents would.
// The dev checks' questions (the termination order's) run in meter scopes of their own, so the count
// is the program's alone, the same in every build: the checks' work is charged to their own scope.
// Statistics are counted in a build with assertions only, so this test requires that build. It moves with any
// rule change that touches this program, and is updated with it.
//
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' --mlir-pass-statistics 2>&1 | FileCheck %s
// CHECK: (S) 251 math-steps
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(($i * $i + 1) * ($j * $j + 2), N) * exp($i + $j) * exp(2 * $i + $j) * exp($i + 3 * $j) * exp(4 * $i + 5 * $j)">) : !m
    marble.return %0 : !m
  }
}
