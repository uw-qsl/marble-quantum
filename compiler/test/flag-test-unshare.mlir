// --marble-test-unshare expands the program's sharing into a tree: an operation used twice is cloned for its second
// use, so every value has one use; add, matmul and kron chains are flattened after. Past the budget of expanded
// trees it is an error. The corpus-wide check, that a program and its unshared tree normalize to equal flattened
// trees, is tests/test_normalize.py::test_sharing_is_invisible.
// RUN: marble-opt %s -split-input-file --marble-test-unshare -verify-diagnostics | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>

// A term used twice becomes two terms, each with one use.
// CHECK-LABEL: marble.program "N >= 1"
// CHECK: %[[A:.*]] = marble.comp "x", "y" (#{{.*}}) : !m
// CHECK: %[[B:.*]] = marble.comp "x", "y" (#{{.*}}) : !m
// CHECK: marble.add %[[B]], %[[A]]
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !m
  %1 = marble.add %0, %0 : (!m, !m) -> !m
  marble.return %1 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// A program with no sharing is unchanged.
// CHECK-LABEL: marble.program "N >= 2"
// CHECK-NEXT: marble.comp
// CHECK-NEXT: marble.return
marble.program "N >= 2" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// Sharing through a chain: the square of a sum is four terms, and the adds flatten to one add of four.
// CHECK-LABEL: marble.program "N >= 3"
// CHECK-COUNT-4: marble.comp
// CHECK-NOT: marble.comp
// CHECK: marble.add {{.*}}, {{.*}}, {{.*}}, {{.*}} :
marble.program "N >= 3" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !m
  %1 = marble.add %0, %0 : (!m, !m) -> !m
  %2 = marble.add %1, %1 : (!m, !m) -> !m
  marble.return %2 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// Doubling 18 times is 2^18 copies, past the budget of expanded trees (100000: Budget::expanded); the pass refuses
// before it builds the tree, and says the budget.
// expected-error@+1 {{its tree is over the budget of expanded trees, 100000}}
marble.program "N >= 4" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !m
  %1 = marble.add %0, %0 : (!m, !m) -> !m
  %2 = marble.add %1, %1 : (!m, !m) -> !m
  %3 = marble.add %2, %2 : (!m, !m) -> !m
  %4 = marble.add %3, %3 : (!m, !m) -> !m
  %5 = marble.add %4, %4 : (!m, !m) -> !m
  %6 = marble.add %5, %5 : (!m, !m) -> !m
  %7 = marble.add %6, %6 : (!m, !m) -> !m
  %8 = marble.add %7, %7 : (!m, !m) -> !m
  %9 = marble.add %8, %8 : (!m, !m) -> !m
  %10 = marble.add %9, %9 : (!m, !m) -> !m
  %11 = marble.add %10, %10 : (!m, !m) -> !m
  %12 = marble.add %11, %11 : (!m, !m) -> !m
  %13 = marble.add %12, %12 : (!m, !m) -> !m
  %14 = marble.add %13, %13 : (!m, !m) -> !m
  %15 = marble.add %14, %14 : (!m, !m) -> !m
  %16 = marble.add %15, %15 : (!m, !m) -> !m
  %17 = marble.add %16, %16 : (!m, !m) -> !m
  %18 = marble.add %17, %17 : (!m, !m) -> !m
  marble.return %18 : !m
}
