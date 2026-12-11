// A divisor's power of a base proved nonzero on the scope cancels against the product's where normalization writes
// formulas (Written.h), as math's meadow reduces x^a·inv(x)^b where x ≠ 0: a flat quotient normalizes as the constant
// or the power it equals, and as its parenthesized twin (once, [i == j]·2·(i + 1)^512 / (i + 1)^512 was a per-value
// loader of α 2·16^512 for 2·I, after 125,678 steps, where the parenthesized one was diagonal⟨identity⟩ in 79). The
// entry's sort is kept, a base that may be 0 keeps its quotient, and a quotient inside an operation's argument is left
// as written (only the entry's product region is written as powers). Each normal form, checked whole, is the one the
// cancelled spelling (or the input itself) has.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

// a quotient of equal powers of a nonzero base: the constant it scales
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 2 * ($i + 1) ^ 5 / ($i + 1) ^ 5">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// the same quotient in parentheses: the same normal form
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 2 * (($i + 1) ^ 5 / ($i + 1) ^ 5)">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 2" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// one power left in the product
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 3 * ($i + 1) ^ 5 / ($i + 1) ^ 4">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: #f1 = #marble.scalar<"3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 3" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// one power left among the divisors
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 2 * ($i + 1) / ($i + 1) ^ 5">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * (1 / ($i + 1) ^ 4)">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 4" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a quotient inside an operation (a power's base) is left as written: only the entry's region is
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 5" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (2 * ($i + 1) ^ 3 / ($i + 1) ^ 3) ^ -1">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * (2 * ($i + 1) ^ 3 / ($i + 1) ^ 3) ^ -1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 5" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// a base that may be 0 keeps its quotient: at i = 1 the entry is 0 (s / 0 = 0)
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 6" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 2 * ($i - 1) ^ 3 / ($i - 1) ^ 3">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i - 1) ^ 3 * (1 / ($i - 1) ^ 3)">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 6" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
