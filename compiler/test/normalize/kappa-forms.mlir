// κ's ends written from their forms: where a literal power of a sum
// reaches an end of a part's range, index-map extraction writes the pin [A − lo = k] and the image A := k + lo from
// the end's form, not its expansion; elsewhere, as before. κ's width is a type's size:
// a size to a literal power is one, so it is written from the ends' forms where that is no larger than the
// polynomial, (n − 1)^3·(N − 1) + 1, and the polynomial's where the powers cancel, N·n + 1 − n. The last program: a κ
// written (n + 1)·(N − 1) + 1 and one written n·N + N − n are one size, by formula equality, so the chain verifies
// and normalizes.
// The programs, as marble source (param N, param n >= 2):
// 1. a power of a sum in a part, its low end a constant: the pin, the image and κ's width keep the power: [| phase(((n - 1)^3 * i + 1) * j, N) | i, j : Range N |]
// 2. the low end a power of a sum: the pin [A − (n − 1)^3 = k] and the image k + (n − 1)^3 written from its form: [| phase(((n - 1)^3 + n * i) * j, N) | i, j : Range N |]
// 3. no power of a sum: written from the polynomials, as before: [| phase((n * i + 1) * j, N) | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// The exponent 200: the bodies hold no expanded coefficient (C(200, 100) has 59 digits).
// RUN: sed "s/\^ 3/^ 200/g" %s | marble-opt - --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s --check-prefix=BIG

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(((n - 1) ^ 3 * $i + 1) * $j, N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(((n - 1) ^ 3 + n * $i) * $j, N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase((n * $i + 1) * $j, N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["(n + 1) * (N - 1) + 1"]>
!m1 = !marble.matrix<["n * N + N - n"], ["N"]>
!m2 = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, n >= 0" {
    %0 = marble.comp "i", "k" (#marble.scalar<"[(n + 1) * $i == $k]">) : !m
    %1 = marble.comp "k", "j" (#marble.scalar<"[$k <= (n + 1) * $j]">) : !m1
    %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
    marble.return %2 : !m2
  }
}

// CHECK: !m = !marble.matrix<["N"], ["(n - 1) ^ 3 * (N - 1) + 1"]>
// CHECK-NEXT: !m1 = !marble.matrix<["(n - 1) ^ 3 * (N - 1) + 1"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[(n - 1) ^ 3 * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"phase(($i + 1) * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1, n >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N * n + 1 - n"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N * n + 1 - n"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[(n - 1) ^ 3 + n * $i - (n - 1) ^ 3 == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"phase(($i + (n - 1) ^ 3) * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1, n >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N * n + 1 - n"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N * n + 1 - n"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[n * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"phase(($i + 1) * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1, n >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["(n + 1) * (N - 1) + 1"]>
// CHECK-NEXT: !m1 = !marble.matrix<["n * N + N - n"], ["(N - 1) * (n + 1) + 1"]>
// CHECK-NEXT: !m2 = !marble.matrix<["(N - 1) * (n + 1) + 1"], ["N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[(n + 1) * $i == $k]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$k <= $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$k == (n + 1) * $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1, n >= 0" {
// CHECK-NEXT:     %0 = marble.comp "i", "k" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "k", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "k", "j" (#f2) : !m2
// CHECK-NEXT:     %3 = marble.matmul %0, %1, %2 : (!m, !m1, !m2) -> !m3
// CHECK-NEXT:     marble.return %3 : !m3
// CHECK-NEXT:   }
// CHECK-NEXT: }

// BIG: !m = !marble.matrix<["N"], ["(n - 1) ^ 200 * (N - 1) + 1"]>
// BIG-NOT: #marble.scalar<"{{.*}}[0-9]{12}
// BIG: (n - 1) ^ 200
// BIG-NOT: #marble.scalar<"{{.*}}[0-9]{12}
