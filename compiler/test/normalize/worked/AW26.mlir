// AW26: the strict expected failure 'index-map extraction against the exponential split'. Expected: its
// normal form under the order.
// The output is the expected form.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (sum $1 : Range (n - 1). (-1) ^ (($j >> $1 & 1) + ($j >> $i + 0 & 1)))">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
// CHECK-NEXT: !m1 = !marble.matrix<[], ["2"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2 ^ n"], ["2 ^ n", "2"]>
// CHECK-NEXT: !m4 = !marble.matrix<["2 ^ n", "2"], ["2 ^ n"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * (-1) ^ ($j >> $i & 1)">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"(-1) ^ $j * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"[$i.1 == $j] * [$i.2 == $j >> $k1 & 1]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "n >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %3 = marble.matmul %1, %2 : (!m1, !m2) -> !m1
// CHECK-NEXT:     %4 = marble.kron %0, %3 : (!m, !m1) -> !m3
// CHECK-NEXT:     %5 = marble.sum "k1" : !marble.shape<["n - 1"]> {
// CHECK-NEXT:       %7 = marble.comp "i", "j" (#f3) : !m4
// CHECK-NEXT:       marble.yield %7 : !m4
// CHECK-NEXT:     } : !m4
// CHECK-NEXT:     %6 = marble.matmul %4, %5 : (!m3, !m4) -> !m
// CHECK-NEXT:     marble.return %6 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
