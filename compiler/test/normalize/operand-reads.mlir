// What each rule application read of its term's operands and what it only carried, in the trace
// (-debug-only=marble-normalize, builds with assertions): matrix distribution at A @ (B + C) @ D passes over A (First
// reads it), reads B + C for its summands only and carries D; identity removal reads every factor it asks is_identity
// of; sum narrowing reads its body; a comprehension's rule has no operand.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' -debug-only=marble-normalize -o /dev/null 2>&1 | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %a = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %b = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m
    %c = marble.comp "i", "j" (#marble.scalar<"[$j < $i]">) : !m
    %d = marble.comp "i", "j" (#marble.scalar<"[$i + $j < N]">) : !m
    %u = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %s = marble.add %b, %c : (!m, !m) -> !m
    %p = marble.matmul %a, %s, %d : (!m, !m, !m) -> !m
    %q = marble.matmul %u, %d : (!m, !m) -> !m
    %r = marble.sum "x" : !marble.shape<["3"]> {
      marble.yield %d : !m
    } : !m
    %t = marble.add %p, %q, %r : (!m, !m, !m) -> !m
    marble.return %t : !m
  }
}

// CHECK: rule `matrix distribution`: t{{[0-9]+}} -> t{{[0-9]+}}
// CHECK-NEXT: left t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: right t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: operands: 0 read, 1 read for its summands, 2 carried
// CHECK: rule `identity removal`: t{{[0-9]+}} -> t{{[0-9]+}}
// CHECK-NEXT: left t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: right t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: operands: 0 read, 1 read
// CHECK: rule `sum narrowing`: t{{[0-9]+}} -> t{{[0-9]+}}
// CHECK-NEXT: left t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: right t{{[0-9]+}} = {{.*}}
// CHECK-NEXT: operands: 0 read
