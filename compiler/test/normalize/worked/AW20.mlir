// AW20: constant extraction and sum sinking over data. Expected: (Σa. c[a])·I₃, whatever c's entries.
// Differs from the expected form: the scale stays over the comprehension under Σ; no rule moves it in.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["3"], ["3"]>
module {
  marble.program "" {
    marble.table @c : scalar ["3"] = ["1", "2", "1 / 2"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.sum "a" : !marble.shape<["3"]> {
      %2 = marble.scale (#marble.scalar<"@c{$a}">) %0 : !m
      marble.yield %2 : !m
    } : !m
    marble.return %1 : !m
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"@c{$a}">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "" {
// CHECK-NEXT:     marble.table @c : scalar ["3"] = ["1", "2", "1 / 2"]
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.sum "a" : !marble.shape<["3"]> {
// CHECK-NEXT:       %2 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:       marble.yield %2 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
