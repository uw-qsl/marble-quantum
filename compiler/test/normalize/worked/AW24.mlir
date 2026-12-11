// AW24: sum sinking blocked: a sum of rank-one terms. Expected: Σa. D_{a+x} @ J @ D_{a+y}.
// Differs from the expected form: the inner-sum product applies to the family: a product of two matrices.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a + $i) * ($a + $j)">) : !m
      marble.yield %1 : !m
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2"], ["N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m1
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f) : !m2
// CHECK-NEXT:     %5 = marble.matmul %3, %4 : (!m1, !m2) -> !m2
// CHECK-NEXT:     %6 = marble.matmul %2, %5 : (!m, !m2) -> !m3
// CHECK-NEXT:     %7 = marble.comp "i", "j" (#f1) : !m3
// CHECK-NEXT:     %8 = marble.matmul %4, %7 : (!m2, !m3) -> !m2
// CHECK-NEXT:     %9 = marble.matmul %2, %8 : (!m, !m2) -> !m3
// CHECK-NEXT:     %10 = marble.comp "i", "j" (#f2) : !m3
// CHECK-NEXT:     %11 = marble.matmul %10, %0 : (!m3, !m) -> !m
// CHECK-NEXT:     %12 = marble.matmul %11, %5 : (!m, !m2) -> !m3
// CHECK-NEXT:     %13 = marble.matmul %11, %8 : (!m, !m2) -> !m3
// CHECK-NEXT:     %14 = marble.add %6, %9, %12, %13 : (!m3, !m3, !m3, !m3) -> !m3
// CHECK-NEXT:     marble.return %14 : !m3
// CHECK-NEXT:   }
// CHECK-NEXT: }
