// Each marble.program answers questions in a Context of its own, holding its tables and consts. A Context shared
// between programs would let the first program's tables answer for the second: the second program below, whose
// [vel[j] < 2] holds for j = 0 and 1, normalized to 0. Two programs in one MLIR context, each the only program of its
// module. The fault shared-program-context fails it.
// RUN: marble-opt %s --pass-pipeline="builtin.module(builtin.module(marble.program(marble-unfold,marble-normalize{enforce-termination-order=true})))" | FileCheck %s

!m = !marble.matrix<["3"], ["3"]>
module {
  module {
    marble.program "" {
      marble.table @vel : index ["3"] = ["5", "5", "5"]
      %0 = marble.comp "i", "j" (#marble.scalar<"[@vel[$j] < 2]">) : !m
      marble.return %0 : !m
    }
  }
  module {
    marble.program "" {
      marble.table @vel : index ["3"] = ["0", "1", "2"]
      %0 = marble.comp "i", "j" (#marble.scalar<"[@vel[$j] < 2]">) : !m
      marble.return %0 : !m
    }
  }
}

// CHECK: !m = !marble.matrix<["3"], ["3"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"0">
// CHECK-NEXT: #f2 = #marble.scalar<"[@vel[$j] < 2] * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   module {
// CHECK-NEXT:     marble.program "" {
// CHECK-NEXT:       marble.table @vel : index ["3"] = ["5", "5", "5"]
// CHECK-NEXT:       %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:       %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:       marble.return %1 : !m
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT:   module {
// CHECK-NEXT:     marble.program "" {
// CHECK-NEXT:       marble.table @vel : index ["3"] = ["0", "1", "2"]
// CHECK-NEXT:       %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:       %1 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:       %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:       marble.return %2 : !m
// CHECK-NEXT:     }
// CHECK-NEXT:   }
// CHECK-NEXT: }
