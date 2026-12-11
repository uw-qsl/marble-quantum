// The rule `exponential split` on powers (the fault exp-any-base): an integer power splits where
// each group of its exponent is at least 0, so 2 ^ (i + N - 1 - j), whose exponent is a natural on the scope but whose
// group -j is not, stays whole (split, it would be 2 ^ -j, a fraction, no integer power); the number power 2.0 ^ (i -
// j) is 2.0 ^ i * 2.0 ^ -j at every point, and splits; 2 ^ ([i < 2] - 1), a number power by its exponent's sort, splits
// into number powers, never the integer power 2 ^ -1; and 2 ^ (i + j), of natural groups, splits.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="exponential split"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 ^ ($i + N - 1 - $j)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2.0 ^ ($i - $j)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 ^ ([$i < 2] - 1)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 ^ ($i + $j)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: #f = #marble.scalar<"2 ^ ($i + N - 1 - $j)">
// CHECK: // -----
// CHECK: #f = #marble.scalar<"2.0 ^ $i * 2.0 ^ (-1 * $j)">
// CHECK: // -----
// CHECK: #f = #marble.scalar<"2.0 ^ [$i < 2] * 2.0 ^ -1">
// CHECK: // -----
// CHECK: #f = #marble.scalar<"2 ^ $i * 2 ^ $j">
