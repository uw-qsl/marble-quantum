// Shared terms in the shapes a one-pass flattening meets: a term used by two roots of its own kind, a term used
// twice by one operation, and a shared Kronecker product. A correct compiler keeps each shared term as it is; under
// the fault flatten-shared, which lets a shared term merge, each stops at once with the compiler's internal error
// instead of copying the term into every user.
// RUN: marble-opt %s --split-input-file --marble-unfold | FileCheck %s
// RUN: %if faults %{ not env MARBLE_COMPILER_FAULT=flatten-shared marble-opt %s --split-input-file --marble-unfold 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FAULT %}
// FAULT-COUNT-3: error: error.internal: MARBLE found a compiler fault during flattening matrix operands.

!m = !marble.matrix<[], []>
module {
  marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"2">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"3">) : !m
    %c = marble.comp "i", "j" (#marble.scalar<"5">) : !m
    %d = marble.comp "i", "j" (#marble.scalar<"7">) : !m
    %s = marble.add %a, %b : (!m, !m) -> !m
    %x = marble.add %s, %c : (!m, !m) -> !m
    %y = marble.add %s, %d : (!m, !m) -> !m
    %r = marble.matmul %x, %y : (!m, !m) -> !m
    marble.return %r : !m
  }
}
// CHECK: %[[S:[0-9]+]] = marble.add %0, %1 :
// CHECK-NEXT: marble.add %[[S]], %2 :
// CHECK-NEXT: marble.add %[[S]], %3 :
// CHECK-NEXT: marble.matmul

// -----

!m = !marble.matrix<[], []>
module {
  marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"2">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"3">) : !m
    %s = marble.matmul %a, %b : (!m, !m) -> !m
    %r = marble.matmul %s, %s : (!m, !m) -> !m
    marble.return %r : !m
  }
}
// CHECK: %[[S:[0-9]+]] = marble.matmul %0, %1 :
// CHECK-NEXT: marble.matmul %[[S]], %[[S]] :

// -----

!m = !marble.matrix<[], []>
module {
  marble.program "" {
    %a = marble.comp "i", "j" (#marble.scalar<"2">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"3">) : !m
    %c = marble.comp "i", "j" (#marble.scalar<"5">) : !m
    %s = marble.kron %a, %b : (!m, !m) -> !m
    %x = marble.kron %s, %c : (!m, !m) -> !m
    %y = marble.kron %c, %s : (!m, !m) -> !m
    %r = marble.add %x, %y : (!m, !m) -> !m
    marble.return %r : !m
  }
}
// CHECK: %[[S:[0-9]+]] = marble.kron %0, %1 :
// CHECK-NEXT: marble.kron %[[S]], %2 :
// CHECK-NEXT: marble.kron %2, %[[S]] :
// CHECK-NEXT: marble.add
