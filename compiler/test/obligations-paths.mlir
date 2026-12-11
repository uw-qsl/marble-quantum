// The path conditions are built where there are sites. A product of 40 brackets and one division puts 41 guards
// into paths (the 40 beside the division, which its site holds too, each once; the second product's 1), not 1600: a
// factor with no site is not given the brackets beside it, and the brackets are joined without a linear search. A
// bracket repeated 64 times (a definition used twice, nested) is one guard. The pass statistics count guards, work and
// not time.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-obligations --mlir-pass-statistics 2>&1 | FileCheck %s
// CHECK: (S) 41 path-guards
// CHECK: (S) 2 sites
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i != 1] * [$i != 2] * [$i != 3] * [$i != 4] * [$i != 5] * [$i != 6] * [$i != 7] * [$i != 8] * [$i != 9] * [$i != 10] * [$i != 11] * [$i != 12] * [$i != 13] * [$i != 14] * [$i != 15] * [$i != 16] * [$i != 17] * [$i != 18] * [$i != 19] * [$i != 20] * [$i != 21] * [$i != 22] * [$i != 23] * [$i != 24] * [$i != 25] * [$i != 26] * [$i != 27] * [$i != 28] * [$i != 29] * [$i != 30] * [$i != 31] * [$i != 32] * [$i != 33] * [$i != 34] * [$i != 35] * [$i != 36] * [$i != 37] * [$i != 38] * [$i != 39] * [$i != 40] * (1 / (2 * $i - 2 * $j + 1))">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * [$i != $j] * (1 / ($i - $j))">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
