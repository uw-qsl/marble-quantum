// The fourth-order first-derivative stencil on Range N, with ends (h = 1, α = Σ|c_d| =
// 3/2): hi is the symbol's supremum (1 + √6/6)·√(√6 − 3/2) = 1.372221980 at every N, lo a character at a fraction of
// the turn (2π·73/256, a root of unity in the exact forms) tapered by (i + 1)(N − i), and r ∈ [α/hi, α/lo] =
// [1.0931176, 1.0931448] at N = 1024: the shift LCU is 9.3% above σ₁ at every size, both ends certified.
// RUN: marblec %s -p N=1024 --no-lower -o %t
// RUN: FileCheck %s --input-file=%t/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-NEXT: "the Rayleigh quotient of the character at 2π·73/256, tapered by (i + 1)(N − i) vector"
// CHECK: "decimal": [
// CHECK-NEXT: "1.372187809"
// CHECK: "hi": {
// CHECK: "rule": [
// CHECK-NEXT: "the symbol's supremum (the Toeplitz symbol)"
// CHECK: "decimal": [
// CHECK-NEXT: "1.372221980"
// CHECK: "ratio": {
// CHECK: "low": [
// CHECK-NEXT: "1.093117602"
// CHECK: "high": [
// CHECK-NEXT: "1.093144823"
// the stencil is shorter than the ends: a verdict "tight" is not given (r stays above 1.0931)
// CHECK: "tight": {
// CHECK-NEXT: "verdict": [
// CHECK-NEXT: "unknown"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 / 3 * ([$j == $i + 1] - [$j == $i - 1]) - 1 / 12 * ([$j == $i + 2] - [$j == $i - 2])">) : !m
    marble.return %0 : !m
  }
}
