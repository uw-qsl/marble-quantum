// The Dirichlet Laplacian's trace bounds: σ₁^(2k) ≥ tr(L^(2k))/N with
// tr(L^(2k)) = C(4k, 2k)·N − β_k exactly from N = 2k, β = 2, 58, 1124 (k = 1, 2, 3), computed from three small matrices.
// At N = 1024: √(6 − 2/N) = 2.449091030, (70 − 58/N)^(1/4) = 2.891922311, (924 − 1124/N)^(1/6) = 3.120273227, which are
// 2.4495, 2.8925, 3.1209 less the 1/N of the ends. At N = 3 only k = 1 holds (k = 2 from N = 4, k = 3 from N = 6):
// √(16/3) = 2.309401076, and the others are not among N = 3's bounds (each size's bounds are its own).
// RUN: marblec %s -p N=3,1024 --no-lower -o %t
// RUN: FileCheck %s --input-file=%t/report.json

// CHECK: "also": [
// CHECK-NEXT: [
// CHECK-NOT: the trace bound, k = {{[23]}}
// CHECK: "rule": "the trace bound, k = 1: tr((AᴴA)^k) = 6·N + -2 from N = 2, over the rank bound N",
// CHECK-NEXT: "decimal": "2.309401076"
// CHECK-NOT: the trace bound, k = {{[23]}}
// CHECK: ],
// CHECK-NEXT: [
// CHECK: "rule": "the trace bound, k = 3: tr((AᴴA)^k) = 924·N + -1124 from N = 6, over the rank bound N",
// CHECK-NEXT: "decimal": "3.120273227"
// CHECK: "rule": "the trace bound, k = 2: tr((AᴴA)^k) = 70·N + -58 from N = 4, over the rank bound N",
// CHECK-NEXT: "decimal": "2.891922311"
// CHECK: "rule": "the trace bound, k = 1: tr((AᴴA)^k) = 6·N + -2 from N = 2, over the rank bound N",
// CHECK-NEXT: "decimal": "2.449091030"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j] - [$j == $i + 1] - [$j == $i - 1]">) : !m
    marble.return %0 : !m
  }
}
