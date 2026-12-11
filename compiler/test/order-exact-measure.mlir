// The measure is exact: exp((i + j)^3 / N)·(i + j) weighs 2^w for a w of more than 63. The components are
// integers of any size, and 2^w is refused only past the bits budget: it must not saturate at 2^64 − 1, which
// would read as −1 in the ordinal and break the termination-order decrease check.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// CHECK: marble.program "N >= 1"
// CHECK: marble.return
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(($i + $j) * ($i + $j) * ($i + $j) / N) * ($i + $j)">) : !m
    marble.return %0 : !m
  }
}
