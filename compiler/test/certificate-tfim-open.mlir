// The open transverse-field Ising spin line on Qubits n (H = −J Σ Z_j Z_(j+1) − h Σ X_j, J = h = 1,
// the last X written beside the family of n − 1 bonds): the product state (1/2, 0, √3/2) of the bonds and fields, less
// the lone X's α, gives lo = 5(n − 1)/4 − 1 = 122.75 at n = 100 (the energy density 5/4),
// against α = (n − 1)√2 + 1 = 141.0071427: r ≤ 1.14873. The bond-2 MPS (lo/n → 1.27240) and the clusters (hi, L = 12)
// that pin r(100) to [1.5446, 1.5690] for the Pauli LCU are not built: the bound
// here is the product state's alone, and its ratio is wider than the spin line's own.
// RUN: marblec %s -p n=100 -c J=1 -c h=1 --no-lower -o %t
// RUN: FileCheck %s --input-file=%t/report.json

// CHECK: "lo": {
// CHECK: "rule": [
// CHECK-NEXT: "the product state with Bloch vector (1/2, 0, 1/2 * sqrt(3)), less the other summand's α"
// CHECK: "decimal": [
// CHECK-NEXT: "122.7500000"
// CHECK: "hi": {
// CHECK: "decimal": [
// CHECK-NEXT: "141.0071427"
// CHECK: "ratio": {
// CHECK: "high": [
// CHECK-NEXT: "1.148734360"
!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 2" {
    marble.const @J
    marble.const @h
    %0 = marble.sum "j" : !marble.shape<["n - 1"]> {
      %1 = marble.comp "i", "j_1" (#marble.scalar<"(-1) ^ ($j_1 >> $j & 1) * [$i == $j_1]">) : !m
      %2 = marble.scale (#marble.scalar<"-@J">) %1 : !m
      %3 = marble.comp "i", "j_2" (#marble.scalar<"(-1) ^ ($j_2 >> $j + 1 & 1) * [$i == $j_2]">) : !m
      %4 = marble.matmul %2, %3 : (!m, !m) -> !m
      %5 = marble.comp "i", "j_3" (#marble.scalar<"[$i == $j_3 xor 1 << $j]">) : !m
      %6 = marble.scale (#marble.scalar<"@h">) %5 : !m
      %7 = marble.scale (#marble.scalar<"-1">) %6 : !m
      %8 = marble.add %4, %7 : (!m, !m) -> !m
      marble.yield %8 : !m
    } : !m
    %9 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << n - 1]">) : !m
    %10 = marble.scale (#marble.scalar<"@h">) %9 : !m
    %11 = marble.scale (#marble.scalar<"-1">) %10 : !m
    %12 = marble.add %0, %11 : (!m, !m) -> !m
    marble.return %12 : !m
  }
}

