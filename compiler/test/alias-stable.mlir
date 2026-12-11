// The aliases (#f, #f1, ... for formulas, !m, !m1, ... for matrix types) are the same in every process: they are
// numbered by where the printer first meets them, never by an address or a hash. The program holds
// many formulas and types that differ, used in an order other than their creation; marble-opt prints it, and
// normalizes it, in separate processes, which an address-ordered numbering would print differently (ASLR), and what
// it prints reads back to itself.
// RUN: marble-opt %s > %t.print1
// RUN: marble-opt %s > %t.print2
// RUN: marble-opt %s > %t.print3
// RUN: diff %t.print1 %t.print2
// RUN: diff %t.print1 %t.print3
// RUN: marble-opt %t.print1 > %t.reprint
// RUN: diff %t.print1 %t.reprint
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true > %t.norm1
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true > %t.norm2
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true > %t.norm3
// RUN: diff %t.norm1 %t.norm2
// RUN: diff %t.norm1 %t.norm3
// RUN: marble-opt %t.norm1 > %t.norm.reprint
// RUN: diff %t.norm1 %t.norm.reprint
// RUN: FileCheck %s < %t.print1

// The first formula met is #f, the next new one #f1, and so on in the order of the program, whatever order they were
// parsed in; the types likewise.
// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["2"]>
// CHECK: #f = #marble.scalar<"$x + $y">
// CHECK-NEXT: #f1 = #marble.scalar<"$x * $y">
// CHECK-NEXT: #f2 = #marble.scalar<"[$x == $y]">
// CHECK-NEXT: #f3 = #marble.scalar<"2 * $x">
// CHECK-NEXT: #f4 = #marble.scalar<"$y + 3">
// CHECK-NEXT: #f5 = #marble.scalar<"$x - $y">
// CHECK-NEXT: #f6 = #marble.scalar<"$x * $x">
// CHECK-NEXT: #f7 = #marble.scalar<"$y * $y">
module {
  marble.program "N >= 1" {
    %0 = marble.comp "x", "y" (#marble.scalar<"$x + $y">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "x", "y" (#marble.scalar<"$x * $y">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !marble.matrix<["N"], ["N"]>
    %3 = marble.comp "x", "y" (#marble.scalar<"2 * $x">) : !marble.matrix<["N"], ["2"]>
    %4 = marble.comp "x", "y" (#marble.scalar<"$y + 3">) : !marble.matrix<["N"], ["N"]>
    %5 = marble.comp "x", "y" (#marble.scalar<"$x - $y">) : !marble.matrix<["N"], ["N"]>
    %6 = marble.comp "x", "y" (#marble.scalar<"$x * $x">) : !marble.matrix<["N"], ["N"]>
    %7 = marble.comp "x", "y" (#marble.scalar<"$y * $y">) : !marble.matrix<["N"], ["N"]>
    %8 = marble.add %7, %6, %5, %4, %2, %1, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %8 : !marble.matrix<["N"], ["N"]>
  }
}
