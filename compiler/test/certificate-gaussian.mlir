// The unbanded Gaussian kernel exp(−(i − j)²/16) on Range N, N = 4096: its coefficients e^(−d²/16) are not among the
// exact constants (rationals, c·√d, roots of unity), so there is no shift family and no symbol, and the matrix is built
// by the per-value loader (the warning below). The only lower bound is an entry's (a corner is 1). The upper bound is
// the loader's α = N: the exponent is real and at most 0, so no entry exceeds 1. The truncation at |d| ≤ 12,
// θ(16) = 7.0898 and lo = θ₁₂ − 283.5/N², and its trace bound, are not built: the test pins what the certificate does
// say, which is sound (1 ≤ σ₁ ≤ 7.09 ≤ 4096).
// RUN: marblec %s -p N=4096 --no-lower -o %t 2>&1 | FileCheck %s --check-prefix=WARN
// RUN: FileCheck %s --input-file=%t/report.json

// WARN: warning: fallback: the piece
// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-NEXT: "its entry at the first row and the first column"
// CHECK: "decimal": [
// CHECK-NEXT: "1.000000000"
// CHECK: "hi": {
// CHECK: "decimal": [
// CHECK-NEXT: "4096.000000"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(-($i - $j) ^ 2 / 16)">) : !m
    marble.return %0 : !m
  }
}

