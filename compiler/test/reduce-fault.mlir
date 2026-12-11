// marble-reduce under a fault: with `weight-diagonal` (compiler/include/marble/Transforms/
// Faults.def) switched on, normalizing the program's first term with the termination order enforced
// (enforce-termination-order) fails the termination check, "the rule `weight
// extraction` did not decrease the termination order". The reducer, with the test that keeps that failure, drops the terms nothing
// reads and leaves a program that still fails. Only in the faults build (tools/fault_check.sh), where the fault points
// are compiled in; the runs without the fault set the switch empty, whatever fault a suite run has on. Without the
// fault the same command succeeds, so there is nothing to reduce.
// REQUIRES: faults
// RUN: not env MARBLE_COMPILER_FAULT=weight-diagonal marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true 2>&1 | FileCheck %s --check-prefix=FAILS
// RUN: env MARBLE_COMPILER_FAULT=weight-diagonal marble-reduce %s -o %t.reduced --reduction-tree="test=%S/../../tools/reduce_interesting.sh test-arg='did not decrease the termination order',marble-opt,--marble-unfold,--marble-normalize=enforce-termination-order=true"
// RUN: FileCheck %s < %t.reduced
// RUN: not env MARBLE_COMPILER_FAULT=weight-diagonal marble-opt %t.reduced --marble-unfold --marble-normalize=enforce-termination-order=true 2>&1 | FileCheck %s --check-prefix=FAILS
// RUN: env MARBLE_COMPILER_FAULT= marble-opt %t.reduced --marble-unfold --marble-normalize=enforce-termination-order=true
// RUN: not env MARBLE_COMPILER_FAULT= marble-reduce %s -o %t.none --reduction-tree="test=%S/../../tools/reduce_interesting.sh test-arg='did not decrease the termination order',marble-opt,--marble-unfold,--marble-normalize=enforce-termination-order=true" 2>&1 | FileCheck %s --check-prefix=NONE

// FAILS: the rule `scale extraction` did not decrease the termination order: [t{{[0-9]+}}] = {{.*}}, [t{{[0-9]+}}] = {{.*}}
// CHECK: marble.program "N >= 1" {
// CHECK-NEXT: marble.comp "i", "j" (#{{.*}}) : !m
// CHECK-NEXT: marble.return
// CHECK-NEXT: }
// NONE: uninterested module will not be reduced
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $1) * ($1 + $j)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"3 * [$i == $j]">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j]">) : !m
    %3 = marble.add %1, %2 : (!m, !m) -> !m
    marble.return %0 : !m
  }
}
