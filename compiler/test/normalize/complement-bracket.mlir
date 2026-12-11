// Every spelling of a complemented bracket is written as the one bracket it equals (Written.h): 1 - [c] for an
// exact one, [not c] and [a != b] read as negate_condition(c) in the orientation the front end writes, so that
// distribution never splits 1 - [c] into a sum that [not c] would not be. An inexact one (2 - [c]) is a sum
// (T01_entry_sum_subtracted.mlir).
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 - [$j <= $i]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[not $j <= $i]">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"(1.0 - [$j <= $i]) * $j">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"(1 - [$i == $j]) * [$i != $j + 1]">) : !m
    %4 = marble.comp "i", "j" (#marble.scalar<"1 - [not $i < $j]">) : !m
    %5 = marble.add %0, %1, %2, %3, %4 : (!m, !m, !m, !m, !m) -> !m
    marble.return %5 : !m
  }
}

// CHECK-NOT: 1 - [
// CHECK-NOT: not $j <= $i
// CHECK-NOT: !=
// CHECK-DAG: #marble.scalar<"[$i < $j]">
// CHECK-DAG: [not $i == $j] * [not $i == $j + 1]
