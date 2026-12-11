// W10: F1, the five rank-one summands, J on all 27 values.
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3", "3", "3"], ["3", "3", "3"]>
module {
  marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<"@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * @vel[$b.2] + @vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: !m1 = !marble.matrix<["3", "3", "3"], ["3", "3", "3"]>
// CHECK-NEXT: #f = #marble.scalar<"@w{$a} * [$a == $b]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"@w{$a} * @vel[$a] * [$a == $b]">
// CHECK-NEXT: #f3 = #marble.scalar<"@vel[$b] * [$a == $b]">
// CHECK-NEXT: #f4 = #marble.scalar<"[$a == $b]">
// CHECK-NEXT: #f5 = #marble.scalar<"3">
// CHECK-NEXT: #f6 = #marble.scalar<"-1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     marble.table @vel : index ["3"] = ["1", "-1", "0"]
// CHECK-NEXT:     marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
// CHECK-NEXT:     %0 = marble.comp "a", "b" (#f) : !m
// CHECK-NEXT:     %1 = marble.kron %0, %0, %0 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %2 = marble.comp "a", "b" (#f1) : !m1
// CHECK-NEXT:     %3 = marble.matmul %1, %2 : (!m1, !m1) -> !m1
// CHECK-NEXT:     %4 = marble.comp "a", "b" (#f2) : !m
// CHECK-NEXT:     %5 = marble.kron %4, %0, %0 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %6 = marble.comp "a", "b" (#f3) : !m
// CHECK-NEXT:     %7 = marble.comp "a", "b" (#f4) : !m
// CHECK-NEXT:     %8 = marble.kron %6, %7, %7 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %9 = marble.matmul %5, %2, %8 : (!m1, !m1, !m1) -> !m1
// CHECK-NEXT:     %10 = marble.scale (#f5) %9 : !m1
// CHECK-NEXT:     %11 = marble.kron %0, %4, %0 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %12 = marble.kron %7, %6, %7 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %13 = marble.matmul %11, %2, %12 : (!m1, !m1, !m1) -> !m1
// CHECK-NEXT:     %14 = marble.scale (#f5) %13 : !m1
// CHECK-NEXT:     %15 = marble.kron %0, %0, %4 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %16 = marble.kron %7, %7, %6 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %17 = marble.matmul %15, %2, %16 : (!m1, !m1, !m1) -> !m1
// CHECK-NEXT:     %18 = marble.scale (#f5) %17 : !m1
// CHECK-NEXT:     %19 = marble.kron %7, %7, %7 : (!m, !m, !m) -> !m1
// CHECK-NEXT:     %20 = marble.scale (#f6) %19 : !m1
// CHECK-NEXT:     %21 = marble.add %3, %10, %14, %18, %20 : (!m1, !m1, !m1, !m1, !m1) -> !m1
// CHECK-NEXT:     marble.return %21 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
