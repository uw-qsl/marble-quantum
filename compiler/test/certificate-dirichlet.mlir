// The Dirichlet Laplacian 2I − S − Sᵀ on Range N: α = 4, the alternating witness
// (−1)^i with the Rayleigh quotient 4 − 2/N, the tapered one (−1)^i (i + 1)(N − i) with 4 − 10/(N² + 2N + 2), and Ritz
// over the tapers above them; hi = α = 4, so r is certified within a part in 10^6 at N = 1024, and tight. The closed
// forms are exact at the printed digits: N = 7 gives 4 − 2/7 and 4 − 10/65, N = 1024 the oracle's 3.9980468750 and
// 3.9999904819 (σ₁ = 2 + 2cos(π/(N + 1)) = 3.9999906060 there).
// RUN: marblec %s -p N=7 --no-lower -o %t.7
// RUN: FileCheck %s --check-prefix=SMALL --input-file=%t.7/report.json
// RUN: marblec %s -p N=1024 --no-lower -o %t.k
// RUN: FileCheck %s --check-prefix=BIG --input-file=%t.k/report.json

// SMALL: "lo": {
// SMALL: "rule": [
// SMALL-NEXT: "Ritz over
// SMALL: "also": [
// SMALL: "rule": "the Rayleigh quotient of the alternating, tapered by (i + 1)(N − i) vector",
// SMALL-NEXT: "decimal": "3.846153846"
// SMALL: "rule": "the Rayleigh quotient of the alternating vector",
// SMALL-NEXT: "decimal": "3.714285714"

// BIG: "lo": {
// BIG: "rule": [
// BIG-NEXT: "Ritz over 3 vectors (alternating, tapered by (i + 1)(N − i) vector; alternating, tapered by ((i + 1)(N − i))² vector; alternating vector)"
// BIG: "decimal": [
// BIG-NEXT: "3.999990605"
// BIG: "ball": [
// BIG-NEXT: "[3.99999060584039{{.*}}, 3.99999060584039{{.*}}]"
// BIG: "rule": "the Rayleigh quotient of the alternating, tapered by (i + 1)(N − i) vector",
// BIG-NEXT: "decimal": "3.999990481"
// BIG: "rule": "the Rayleigh quotient of the alternating vector",
// BIG-NEXT: "decimal": "3.998046875"
// BIG: "hi": {
// BIG: "rule": [
// BIG-NEXT: "a result's α"
// BIG: "ratio": {
// BIG: "low": [
// BIG-NEXT: "1.000000000"
// BIG: "high": [
// BIG-NEXT: "1.000002349"
// BIG: "tight": {
// BIG-NEXT: "verdict": [
// BIG-NEXT: "yes"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]">) : !m
    marble.return %0 : !m
  }
}
