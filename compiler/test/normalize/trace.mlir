// The trace (-debug-only=marble-normalize, builds with assertions): each rule applied, its left and right sides, and
// the termination order's value of each, the right below the left; a
// comprehension's value ω^(ω^α) for its measure α, a settled one's 3. The fork check off, so that only the strategy's
// applications are traced.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' -debug-only=marble-normalize -o /dev/null 2>&1 | FileCheck %s

!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["N"], ["N"]>
!m2 = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i <= $j]">) : !m1
      marble.yield %1 : !m1
    } : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m1
    %3 = marble.sum "a" : !marble.shape<["2"]> {
      %4 = marble.comp "i", "j" (#marble.scalar<"$a * [$i == $j]">) : !m2
      %5 = marble.kron %4, %2 : (!m2, !m1) -> !m
      marble.yield %5 : !m
    } : !m
    %6 = marble.add %0, %3 : (!m, !m) -> !m
    marble.return %6 : !m
  }
}

// CHECK: rule `selector pushing`: t1 -> t7
// CHECK:   order: [t1] = ω^(ω^(ω^(ω^(9) + ω^(6) + ω^(4)·10 + ω^(1)·6 + 2))), [t7] = ω^(ω^(ω^(8) + ω^(7) + ω^(6) + ω^(4)·21 + ω^(1)·15 + 4)), below
// CHECK: rule `pinned-sum collapse`: t7 -> t8, a comprehension of sum $1 : Range 2. [$x1.1 == $1] * [$1 == $y1.1] * ($1 + 1) * [$x1.2 <= $y1.2]
// CHECK:   order: [t7] = ω^(ω^(ω^(8) + ω^(7) + ω^(6) + ω^(4)·21 + ω^(1)·15 + 4)), [t8] = ω^(ω^(ω^(6) + ω^(4)·20 + ω^(1)·10 + 4)), below
// CHECK: rule `scale extraction`: t8 -> t11, a comprehension of [$x1.1 == $y1.1] * ($x1.1 + 1) * [$x1.2 <= $y1.2]
// CHECK:   order: [t8] = ω^(ω^(ω^(6) + ω^(4)·20 + ω^(1)·10 + 4)), [t11] = ω^(ω^(ω^(6) + ω^(4)·10 + ω^(1)·7 + 4) + ω^(ω^(4)·4 + ω^(1)·10 + 4)), below
// CHECK: rule `Kronecker split`: t9 -> t14, a comprehension of ($x1.1 + 1) * [($x1.1, $x1.2) == ($y1.1, $y1.2)]
// CHECK:   order: [t9] = ω^(ω^(ω^(4)·4 + ω^(1)·10 + 4)), [t14] = 15, below
// CHECK: rule `Kronecker split`: t10 -> t17, a comprehension of [$x1.1 == $y1.1] * [$x1.2 <= $y1.2]
// CHECK:   order: [t10] = ω^(ω^(ω^(6) + ω^(4)·10 + ω^(1)·7 + 4)), [t17] = 15, below
// CHECK: rule `interchange`: t18 -> t21
// CHECK:   order: [t18] = 225, [t21] = 99, below
// CHECK: rule `identity removal`: t19 -> t12
// CHECK:   order: [t19] = 9, [t12] = 3, below
// CHECK: rule `identity removal`: t20 -> t16
// CHECK:   order: [t20] = 9, [t16] = 3, below
// CHECK: rule `sum narrowing`: t5 -> t24
// CHECK:   order: [t5] = ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2)·2)·16 + ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2))·32 + 15, [t24] = ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2)·2)·4 + ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2))·8 + 3, below
// CHECK: rule `sum sinking`: t23 -> t25
// CHECK:   order: [t23] = ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2)·2) + ω^(ω^(ω^(8) + ω^(4)·4 + ω^(2) + ω^(1)·5 + 2))·2, [t25] = ω^(ω^(ω^(8) + ω^(4)·4 + ω^(1)·6 + 2)), below
// CHECK: rule `constant extraction`: t25 -> t26, a comprehension of (sum $1 : Range 2. $1) * [$i == $j]
// CHECK:   order: [t25] = ω^(ω^(ω^(8) + ω^(4)·4 + ω^(1)·6 + 2)), [t26] = 3, below
