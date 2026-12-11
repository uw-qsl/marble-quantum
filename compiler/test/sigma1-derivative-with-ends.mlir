// The fourth-order first-derivative stencil with ends: c_±1 = ±2/3,
// c_±2 = ∓1/12 on Range N, α = Σ|c_d| = 3/2, symbol a(t) = i·((4/3)sin t − (1/6)sin 2t) with sup|a| = 1.372221980 (cos t =
// 1 − √6/2), a bound at every N for the matrix with ends. The plane wave at 2π·73/256 (a root of unity near the symbol's
// maximizer) tapered by (i + 1)(N − i) reaches 1.370326691 at N = 64 and 1.372187809 at N = 1024, within 3·10⁻⁵ of σ₁ =
// 1.372214508; the report's r is in [1.5/1.372221980, 1.5/lo] = [1.0931, 1.0931…].
// RUN: rm -rf %t.d && marblec %s -p N=8,64,1024 --no-lower -o %t.d
// RUN: FileCheck %s --input-file=%t.d/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-COUNT-3: "the Rayleigh quotient of the character at 2π·73/256, tapered by (i + 1)(N − i) vector"
// CHECK: "1.278386405"
// CHECK: "1.370326691"
// CHECK: "1.372187809"
// CHECK: "hi": {
// CHECK: "rule": [
// CHECK-COUNT-3: "the symbol's supremum (the Toeplitz symbol)"
// CHECK: "1.372221980"
// CHECK: "ratio": {
// CHECK: "1.093117602"
// CHECK: "1.093117602"
// CHECK: "1.093117602"
// CHECK: "1.173354155"
// CHECK: "1.094629485"
// CHECK: "1.093144823"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 5" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2/3 * ([$j == $i + 1] - [$j == $i - 1]) - 1/12 * ([$j == $i + 2] - [$j == $i - 2])">) : !m
    marble.return %0 : !m
  }
}
