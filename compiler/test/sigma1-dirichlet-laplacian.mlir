// The σ₁ certificate on the Dirichlet Laplacian 2I − S − Sᵀ on Range N.
// σ₁ =2 + 2cos(π/(N + 1)), α = 4. The report lists the vectors it tried, so each closed form is pinned:
// - the alternating vector: 4 − 2/N (3.5 at N = 4, 3.75 at N = 8);
// - the tapered vector (−1)^i·(i + 1)(N − i): 4 − 10/(N² + 2N + 2) (3.615384615 = 4 − 10/26 at N = 4, 3.878048780 =
//   4 − 10/82 at N = 8);
// - Ritz over two and three of these (the three: not a bound at N = 4, where the Gram matrix of the three tapers is
//   singular, 3.879385211 against σ₁ = 3.879385242 at N = 8);
// each size's headline is its best (the two at N = 4, the three at N = 8), and α/lo → 1: tight.
// RUN: rm -rf %t.d && marblec %s -p N=4,8 --no-lower -o %t.d
// RUN: FileCheck %s --input-file=%t.d/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-NEXT: "Ritz over 2 vectors (alternating, tapered by (i + 1)(N − i) vector; alternating, tapered by ((i + 1)(N − i))² vector)",
// CHECK-NEXT: "Ritz over 3 vectors (alternating, tapered by (i + 1)(N − i) vector; alternating, tapered by ((i + 1)(N − i))² vector; alternating vector)"
// CHECK: "decimal": [
// CHECK-NEXT: "3.618033988",
// CHECK-NEXT: "3.879385211"
// CHECK: "also": [
// CHECK-NEXT: [
// CHECK: "rule": "the Rayleigh quotient of the alternating, tapered by (i + 1)(N − i) vector"
// CHECK-NEXT: "decimal": "3.615384615"
// CHECK: "rule": "the Rayleigh quotient of the alternating vector"
// CHECK-NEXT: "decimal": "3.500000000"
// CHECK: ],
// CHECK-NEXT: [
// CHECK: "rule": "Ritz over 2 vectors (alternating, tapered by (i + 1)(N − i) vector; alternating, tapered by ((i + 1)(N − i))² vector)"
// CHECK-NEXT: "decimal": "3.879384403"
// CHECK: "rule": "the Rayleigh quotient of the alternating, tapered by (i + 1)(N − i) vector"
// CHECK-NEXT: "decimal": "3.878048780"
// CHECK: "rule": "the Rayleigh quotient of the alternating, tapered by ((i + 1)(N − i))² vector"
// CHECK: "rule": "the Rayleigh quotient of the alternating vector"
// CHECK-NEXT: "decimal": "3.750000000"
// CHECK: "hi": {
// CHECK: "rule": [
// CHECK-NEXT: "a result's α"
// CHECK: "4.000000000"
// CHECK: "tight": {
// CHECK: "verdict": [
// CHECK-NEXT: "yes",
// CHECK-NEXT: "yes"
// CHECK: "constant": [
// CHECK-NEXT: "1.062500000",
// CHECK-NEXT: "1.062500000"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]">) : !m
    marble.return %0 : !m
  }
}
