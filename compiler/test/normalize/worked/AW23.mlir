// AW23: sum sinking blocked: a sum of maps. Expected: Σk. ⟦st[k]·[x = y + k − 1]⟧.
// Differs from the expected form: the scale stays over the comprehension under Σ, as in AW20.
// The normal form, checked whole; in the builds with assertions, the termination order and the fork check
// on every application.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    marble.table @st : scalar ["3"] = ["-1", "2", "-1"]
    %0 = marble.sum "k" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + $k - 1]">) : !m
      %2 = marble.scale (#marble.scalar<"@st{$k}">) %1 : !m
      marble.yield %2 : !m
    } : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j + $k - 1]">
// CHECK-NEXT: #f1 = #marble.scalar<"@st{$k}">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     marble.table @st : scalar ["3"] = ["-1", "2", "-1"]
// CHECK-NEXT:     %0 = marble.sum "k" : !marble.shape<["3"]> {
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       %2 = marble.scale (#f1) %1 : !m
// CHECK-NEXT:       marble.yield %2 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
