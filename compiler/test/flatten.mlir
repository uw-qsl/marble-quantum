// RUN: marble-opt %s --split-input-file --marble-unfold | FileCheck %s
// RUN: %if faults %{ not env MARBLE_COMPILER_FAULT=flatten-shared marble-opt %s --split-input-file --marble-unfold 2>&1 | FileCheck %s --check-prefix=FAULT %}

// Removing a dead user's dependants exposes a single use inside a binder.
!m = !marble.matrix<[], []>
module {
  marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"2">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"3">) : !m
    %pair = marble.add %a, %b : (!m, !m) -> !m
    %dead = marble.scale (#marble.scalar<"4">) %pair : !m
    %discard = marble.scale (#marble.scalar<"5">) %dead : !m
    %unused = marble.sum "unused" : !marble.shape<["2"]> {
      %ignored = marble.add %pair, %b : (!m, !m) -> !m
      marble.yield %ignored : !m
    } : !m
    %sum = marble.sum "k" : !marble.shape<["2"]> {
      %term = marble.comp "i", "j" (#marble.scalar<"$k">) : !m
      %result = marble.add %a, %pair, %term : (!m, !m, !m) -> !m
      marble.yield %result : !m
    } : !m
    marble.return %sum : !m
  }
}

// CHECK: %[[A:[0-9]+]] = marble.comp
// CHECK-NEXT: %[[B:[0-9]+]] = marble.comp
// CHECK-NEXT: %{{[0-9]+}} = marble.sum
// CHECK-NEXT: %[[TERM:[0-9]+]] = marble.comp
// CHECK-NEXT: %[[RESULT:[0-9]+]] = marble.add %[[A]], %[[A]], %[[B]], %[[TERM]]
// CHECK-NEXT: marble.yield %[[RESULT]]

// -----

// Only one user has the same operation name, but the other use still needs %pair.
!m = !marble.matrix<[], []>
module {
  marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"2">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"3">) : !m
    %pair = marble.add %a, %b : (!m, !m) -> !m
    %both = marble.add %a, %pair : (!m, !m) -> !m
    %result = marble.matmul %pair, %both : (!m, !m) -> !m
    marble.return %result : !m
  }
}

// CHECK: %[[PAIR:[0-9]+]] = marble.add
// CHECK-NEXT: %[[BOTH:[0-9]+]] = marble.add %{{[0-9]+}}, %[[PAIR]]
// CHECK-NEXT: %[[RESULT:[0-9]+]] = marble.matmul %[[PAIR]], %[[BOTH]]
// CHECK-NEXT: marble.return %[[RESULT]]
// FAULT: error: error.internal: MARBLE found a compiler fault during flattening matrix operands.
