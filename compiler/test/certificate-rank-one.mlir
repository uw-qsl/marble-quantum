// u·1ᵀ − I with u(i) = i + 1 on Range N: V = [u, 1] spans a reducing subspace, the Ritz
// matrices have polynomial entries and σ₁² is the larger root of a quadratic in N, exact at every N: 577782.3976215 at
// N = 1000 (σ₁ ~ N²/√3, so α/σ₁ → √3 = 1.7321: the encoding is 1.73 times σ₁, and the ratio's upper end says so).
// RUN: marblec %s -p N=1000 --no-lower -o %t
// RUN: FileCheck %s --input-file=%t/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-NEXT: "Ritz over 2 vectors (uniform vector; uniform, tapered by i vector)"
// CHECK: "decimal": [
// CHECK-NEXT: "577782.3976"
// CHECK: "hi": {
// CHECK: "rule": [
// CHECK-NEXT: "a result's α"
// CHECK: "ratio": {
// CHECK: "high": [
// CHECK-NEXT: "1.730757123"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + 1 - [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
