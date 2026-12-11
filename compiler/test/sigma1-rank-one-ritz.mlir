// u·1ᵀ − I with u(i) = i + 1 on Range N: span(u, 1) reduces it, so
// Ritz over the uniform vector and the vector i is exact, σ₁ = 577782.3976215 at N = 1000 (~N²/√3). The report lists
// the single vectors, below it.
// RUN: rm -rf %t.d && marblec %s -p N=2,3,1000 --no-lower -o %t.d
// RUN: FileCheck %s --input-file=%t.d/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-COUNT-3: "Ritz over 2 vectors (uniform vector; uniform, tapered by i vector)"
// CHECK: "2.288245611"
// CHECK: "5.585578229"
// CHECK: "577782.3976"
// CHECK: "also": [
// CHECK: "rule": "Ritz over 3 vectors
// CHECK: "rule": "the Rayleigh quotient of the uniform vector"
// CHECK-NEXT: "decimal": "5.000000000"
// CHECK: "rule": "Ritz over 3 vectors
// CHECK: "rule": "the Rayleigh quotient of the uniform vector"
// CHECK-NEXT: "decimal": "500499.0000"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + 1 - [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
