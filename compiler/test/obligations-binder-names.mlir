// A bound variable in a message and in the report is named by its binder's kind and level,
// `sum#1` for the outermost formula sum around the site, `sum#2` for the next, `prod#1` for a product outermost; the
// source's name is not kept (the core text names a bound variable by level), and the internal name of the opened
// variable (b0, b1, ...) never shows. Four comprehensions: a sum, two nested sums, a product around a sum, and a sum
// beside a site outside it (no binder name). The programs, as marble source:
// 1. param n >= 1; [| sum k : Range n. 1 / (k + 1 - i) | i, j : Range n |]
// 2. param n >= 1; [| sum k : Range n. sum l : Range n. 1 / (k + l + 1 - i) | i, j : Range n |]
// 3. param n >= 1; [| prod k : Range n. sum l : Range n. 1 / (k - l - i) | i, j : Range n |]
// 4. param n >= 1; [| (sum k : Range n. k) * (1 / (i - j)) | i, j : Range n |]
// RUN: marble-opt %s --marble-obligations='exploratory=true' 2>&1 | FileCheck %s --implicit-check-not=b0 --implicit-check-not=b1
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s --check-prefix=REPORT < %t.json
// CHECK: warning: zero: `1 / (sum#1 + 1 - i)` reaches the convention "s / 0 = 0" at n = 2, i = 1, sum#1 = 0; the obligation is sum#1 + 1 - i != 0
// CHECK: warning: zero: `1 / (sum#1 + sum#2 + 1 - i)` reaches the convention "s / 0 = 0" at n = 2, i = 1, sum#1 = 0, sum#2 = 0; the obligation is sum#1 + sum#2 + 1 - i != 0
// CHECK: warning: zero: `1 / (prod#1 - sum#2 - i)` reaches the convention "s / 0 = 0" at n = 1, i = 0, prod#1 = 0, sum#2 = 0
// CHECK: warning: zero: `1 / (i - j)` reaches the convention "s / 0 = 0" at n = 1, i = 0, j = 0; the obligation is i - j != 0
// REPORT: "site": "1 / (sum#1 + 1 - i)", {{.*}}"witness": {"n": "2", "i": "1", "sum#1": "0"}
// REPORT: "site": "1 / (sum#1 + sum#2 + 1 - i)"
// REPORT: "site": "1 / (prod#1 - sum#2 - i)"
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $k : Range n. 1 / ($k + 1 - $i)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"sum $k : Range n. sum $l : Range n. 1 / ($k + $l + 1 - $i)">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"prod $k : Range n. sum $l : Range n. 1 / ($k - $l - $i)">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"(sum $k : Range n. $k) * (1 / ($i - $j))">) : !m
    marble.return %0 : !m
  }
}
