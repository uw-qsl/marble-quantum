// An opened formula binder's variable never takes a name the program writes: b0, b1 are the program's
// own here, so a site in a comprehension over b0 and b1 shows them as written, while the sums in the first comprehension
// show as sum#1 and sum#2 (the names given to their variables avoid b0 and b1).
// RUN: marble-opt %s --marble-obligations='exploratory=true' 2>&1 | FileCheck %s
// CHECK: warning: zero: `1 / (sum#1 + sum#2 - i)` reaches
// CHECK: warning: zero: `1 / (b0 - b1)` reaches the convention "s / 0 = 0" at n = 1, b0 = 0, b1 = 0; the obligation is b0 - b1 != 0
// CHECK: warning: zero: `1 / (sum#1 - b0)` reaches
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $k : Range n. sum $l : Range n. 1 / ($k + $l - $i)">) : !m
    %1 = marble.comp "b0", "b1" (#marble.scalar<"1 / ($b0 - $b1)">) : !m
    %2 = marble.comp "b0", "j" (#marble.scalar<"sum $k : Range n. 1 / ($k - $b0)">) : !m
    %3 = marble.add %0, %1, %2 : (!m, !m, !m) -> !m
    marble.return %3 : !m
  }
}
