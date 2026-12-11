// REQUIRES: faults
// RUN: marblec %s -o %t.clean
// RUN: not env MARBLE_COMPILER_FAULT=layout-extent-after-cut marblec %s -o %t.fault 2>&1 | FileCheck %s
// CHECK: error.internal: MARBLE found a compiler fault during writing a circuit layout.
// CHECK-SAME: A circuit layout extent must be an integer
// CHECK: Please report the smallest program

!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
