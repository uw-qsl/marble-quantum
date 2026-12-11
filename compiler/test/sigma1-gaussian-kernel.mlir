// The unbanded Gaussian kernel exp(−(i − j)²/16) on Range N: its
// entries are no polynomial of the brackets, the class the witnesses' sums close (the vectors' sums have no closed
// form), so no Rayleigh quotient is claimed, nor Ritz: lo stays at the largest entry the corner rule reads (σ₁ ≥ 1), and
// the trace bound of the reference table is out of this class too (a sum of exp((i − j)²/8) has no closed form).
// RUN: rm -rf %t.d && marblec %s -p N=2,3 --no-lower -o %t.d
// RUN: FileCheck %s --input-file=%t.d/report.json --implicit-check-not=Rayleigh --implicit-check-not=Ritz

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-COUNT-2: "its entry at the first row and the first column"
// CHECK: "1.000000000"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(0 - ($i - $j) * ($i - $j) / 16)">) : !m
    marble.return %0 : !m
  }
}
