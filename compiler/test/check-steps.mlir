// A dev check that runs out of its own steps ends inconclusive, never the compilation: with an
// allowance of 2 steps a check, the termination order's comparisons and the fork check stop early, and the program
// normalizes as in a release build, which runs neither; with the default allowance the checks run through.
// REQUIRES: asserts
// RUN: marble-opt %S/redex-found.mlir --marble-unfold --marble-normalize='check-steps=2 fork-check=true enforce-termination-order=true' -debug-only=marble-normalize 2>&1 | FileCheck %s --check-prefix=CUT --implicit-check-not=error
// RUN: marble-opt %S/redex-found.mlir --marble-unfold --marble-normalize='fork-check=true enforce-termination-order=true' -debug-only=marble-normalize 2>&1 | FileCheck %s --check-prefix=FULL --implicit-check-not=error --implicit-check-not='ran out'

// CUT: order: the check ran out of its steps at the rule `exponential split`
// CUT: fork check: ran out of its steps
// CUT: marble.program
// FULL: marble.program
