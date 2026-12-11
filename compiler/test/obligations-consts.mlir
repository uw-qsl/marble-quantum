// A site that reads a const has no point to visit: a const is not a parameter, its value is not
// given at check, and the search knows it from the polynomial, before the walk. Forty such sites take few steps each;
// walking the box for each of them would take far more.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-obligations='exploratory=true' --mlir-pass-statistics 2>&1 | FileCheck %s
// CHECK: (S) 250 math-steps
// CHECK: (S) 40 sites
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    marble.const @c
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i * 0 + @c - 1) + 1 / ($i * 1 + @c - 2) + 1 / ($i * 2 + @c - 3) + 1 / ($i * 3 + @c - 4) + 1 / ($i * 4 + @c - 5) + 1 / ($i * 5 + @c - 6) + 1 / ($i * 6 + @c - 7) + 1 / ($i * 7 + @c - 8) + 1 / ($i * 8 + @c - 9) + 1 / ($i * 9 + @c - 10) + 1 / ($i * 10 + @c - 11) + 1 / ($i * 11 + @c - 12) + 1 / ($i * 12 + @c - 13) + 1 / ($i * 13 + @c - 14) + 1 / ($i * 14 + @c - 15) + 1 / ($i * 15 + @c - 16) + 1 / ($i * 16 + @c - 17) + 1 / ($i * 17 + @c - 18) + 1 / ($i * 18 + @c - 19) + 1 / ($i * 19 + @c - 20) + 1 / ($i * 20 + @c - 21) + 1 / ($i * 21 + @c - 22) + 1 / ($i * 22 + @c - 23) + 1 / ($i * 23 + @c - 24) + 1 / ($i * 24 + @c - 25) + 1 / ($i * 25 + @c - 26) + 1 / ($i * 26 + @c - 27) + 1 / ($i * 27 + @c - 28) + 1 / ($i * 28 + @c - 29) + 1 / ($i * 29 + @c - 30) + 1 / ($i * 30 + @c - 31) + 1 / ($i * 31 + @c - 32) + 1 / ($i * 32 + @c - 33) + 1 / ($i * 33 + @c - 34) + 1 / ($i * 34 + @c - 35) + 1 / ($i * 35 + @c - 36) + 1 / ($i * 36 + @c - 37) + 1 / ($i * 37 + @c - 38) + 1 / ($i * 38 + @c - 39) + 1 / ($i * 39 + @c - 40)">) : !m
    marble.return %0 : !m
  }
}
