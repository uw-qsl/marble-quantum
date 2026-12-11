// W8: scale extraction before the Kronecker split (not u kron 1^T).
// The normal form, checked whole: the same text in every run; in dev and asan builds, every rule
// application checked against the termination order, and every term reached forked (Order.h).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3"], ["3"]>
module {
  marble.program "" {
    marble.table @u : scalar ["3"] = ["0.5", "1", "2"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@u{$i}">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: #f = #marble.scalar<"@u{$i} * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     marble.table @u : scalar ["3"] = ["0.5", "1", "2"]
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
