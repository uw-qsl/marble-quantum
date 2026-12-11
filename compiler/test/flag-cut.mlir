// --marble-cut='cut="N >= 8, n >= 3"' raises each named parameter's minimum to at least the
// target, before normalization, which then decides on the cut domain. Its errors: a target that is not a parameter
// of the program, and a cut that is not a domain's text. A target below the minimum leaves it. The same cases run
// under pytest through the entry point (tests/test_normalize.py).
// RUN: marble-opt %s -split-input-file --marble-cut='cut="N >= 8, n >= 3"' -verify-diagnostics | FileCheck %s

// A target above the minimum raises it; a parameter with no target keeps its own (the domain prints sorted).
// CHECK: marble.program "N >= 8, d >= 2, n >= 3" {
marble.program "N >= 1, n >= 3, d >= 2" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A target at or below the minimum leaves it.
// CHECK: marble.program "N >= 20, n >= 5" {
marble.program "N >= 20, n >= 5" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A parameter the program does not have: the first target that is not one.
// expected-error@+1 {{the target n = 3: n is not a parameter of the program, whose domain is "N >= 1"}}
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
