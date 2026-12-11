// A product's equal sums are one power where normalization writes formulas (Written.h): copies of a sum read on one
// side or on none normalize exactly as their power does, so that scale split never cuts them one at a time (once,
// sq(sq(...(i + 1))) by `def sq(x) = x * x`, 32 copies, took 385,186 steps where (i + 1)^32 took about 2,000). A sum
// read on both sides keeps its copies, which distribution multiplies out; a repeated bracket and a repeated factor that
// is no sum stay as written. Each normal form, checked whole, is the one the power spelling (or the input itself) has.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

// three copies of a sum read on the row: the normal form of its cube
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1) * ($i + 1) * ($i + 1)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1) ^ 3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a sum read on neither side, beside one read on the row: its square
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * (N + 1) * (N + 1)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + 1) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"(N + 1) ^ 2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.scale (#f2) %2 : !m
// CHECK-NEXT:     marble.return %3 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a sum beside its own power: one power
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1) ^ 2 * ($i + 1)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1) ^ 3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 3" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a sum read on both sides keeps its copies, which distribution multiplies out
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i - $j) * ($i - $j)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i * $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"-1">
// CHECK-NEXT: #f5 = #marble.scalar<"$j * $j * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 4" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.matmul %3, %1, %4 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %6 = marble.scale (#f4) %5 : !m
// CHECK-NEXT:     %7 = marble.comp "i", "j" (#f5) : !m
// CHECK-NEXT:     %8 = marble.matmul %1, %7 : (!m, !m) -> !m
// CHECK-NEXT:     %9 = marble.add %2, %6, %6, %8 : (!m, !m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %9 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a repeated bracket is one bracket: its power is itself (a bracket is 0 or 1)
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 5" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j] * [$i <= $j] * ($i + 1)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + 1) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 5" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a repeated factor that is no sum stays as written
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 6" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * $i * $i">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * $i * $i">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 6" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
