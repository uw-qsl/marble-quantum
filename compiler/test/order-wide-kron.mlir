// The dev check's termination order on a ⊗ of twelve comprehensions under a ⊕: the value of the
// ⊗ is a product of twelve binomials, 2^12 terms in normal form. The comparison reads the terms of both sides in decreasing
// order and takes the factors they share away first, so it ends at the first difference: the dev and asan builds, which
// run the check, normalize this program as the release build does, within the terms budget.
// The work of the comparison is counted in test/OrdinalTest.cpp (marble_math_tests), not timed here.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// CHECK: marble.program
// CHECK: marble.kron
// CHECK: marble.return
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2"], ["2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2"]>
!m2 = !marble.matrix<["2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2"], ["2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2", "2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5)">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7)">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11)">) : !m
    %4 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13)">) : !m
    %5 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17)">) : !m
    %6 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19)">) : !m
    %7 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19) * phase($i * $j, 23)">) : !m
    %8 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19) * phase($i * $j, 23) * phase($i * $j, 29)">) : !m
    %9 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19) * phase($i * $j, 23) * phase($i * $j, 29) * phase($i * $j, 31)">) : !m
    %10 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19) * phase($i * $j, 23) * phase($i * $j, 29) * phase($i * $j, 31) * phase($i * $j, 37)">) : !m
    %11 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, 3) * phase($i * $j, 5) * phase($i * $j, 7) * phase($i * $j, 11) * phase($i * $j, 13) * phase($i * $j, 17) * phase($i * $j, 19) * phase($i * $j, 23) * phase($i * $j, 29) * phase($i * $j, 31) * phase($i * $j, 37) * phase($i * $j, 41)">) : !m
    %12 = marble.kron %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11 : (!m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m) -> !m1
    %13 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %12 : !m1
    } : !m2
    marble.return %13 : !m2
  }
}

