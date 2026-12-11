// An Index power's negative exponent is an obligation: proved under a guard, by a variable's range and for the bases 1 and
// -1; witnessed where a true path reaches it; and the error says what fixes the program.
// RUN: not marble-opt %s --split-input-file --marble-obligations 2>&1 | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    // CHECK: error: power: `2 ^ (i - 1)` reaches the convention "an Index power at a negative exponent is 0" at N = 1, i = 0; the obligation is i - 1 >= 0; guard it with `[i - 1 >= 0]`
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == 2 ^ ($i - 1)]">) : !m
    marble.return %0 : !m
  }
}

// -----

!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 0" {
    // CHECK: error: power: `2 ^ (n - 3)` reaches the convention{{.*}}; `param n >= 3` rules it out
    %0 = marble.comp "i", "j" (#marble.scalar<"[$j == 2 ^ (n - 3)]">) : !m
    marble.return %0 : !m
  }
}

// -----

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    // CHECK-NOT: power:
    %0 = marble.comp "i", "j" (#marble.scalar<"[0 <= $i - 1] * [$j == 2 ^ ($i - 1)] + [$j == (-1) ^ ($i - 1)] + [$j == 2 ^ (N - 1 - $i)] + [$j == (sum $1 : Range N. 2 ^ (N - 1 - $1))]">) : !m
    marble.return %0 : !m
  }
}
