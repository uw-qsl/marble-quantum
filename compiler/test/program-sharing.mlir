// A term used twice is one value, and a formula used twice one attribute: an add whose operand
// is an add used twice is not flattened, since merging that operand into its users would copy it, and verifies; the
// formula prints once, under its alias, and both comprehensions refer to it.
// RUN: marble-opt %s | FileCheck %s

// CHECK: #[[F:f[0-9]*]] = #marble.scalar<"[$x == $y]">
// CHECK-NOT: #marble.scalar<"[$x == $y]">
// CHECK: %[[C:.*]] = marble.comp "x", "y" (#[[F]])
// CHECK: %[[D:.*]] = marble.comp "y", "x" (#[[F]])
// CHECK: %[[A:.*]] = marble.add %[[C]], %[[D]]
// CHECK: marble.add %[[A]], %[[A]]
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "y", "x" (#marble.scalar<"[$x == $y]">) : !marble.matrix<["N"], ["N"]>
  %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %3 = marble.add %2, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %3 : !marble.matrix<["N"], ["N"]>
}
