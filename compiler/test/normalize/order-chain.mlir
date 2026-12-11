// A chain of ten dsums (wd250 is the same with 250): the values of the termination order are numbers, built
// once and read from the pool, and the order's work is a statistic of the pass (order-steps), here 577. The
// order's reductions grow linearly with the chain's length, not cubically.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' --mlir-pass-statistics 2>&1 | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %0 : !m
    } : !m1
    %2 = marble.matmul %0, %0 : (!m, !m) -> !m
    %3 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %2 : !m
    } : !m1
    %4 = marble.matmul %2, %0 : (!m, !m) -> !m
    %5 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %4 : !m
    } : !m1
    %6 = marble.matmul %4, %0 : (!m, !m) -> !m
    %7 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %6 : !m
    } : !m1
    %8 = marble.matmul %6, %0 : (!m, !m) -> !m
    %9 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %8 : !m
    } : !m1
    %10 = marble.matmul %8, %0 : (!m, !m) -> !m
    %11 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %10 : !m
    } : !m1
    %12 = marble.scale (#marble.scalar<"2">) %11 : !m1
    %13 = marble.matmul %10, %0 : (!m, !m) -> !m
    %14 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %13 : !m
    } : !m1
    %15 = marble.matmul %13, %0 : (!m, !m) -> !m
    %16 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %15 : !m
    } : !m1
    %17 = marble.matmul %15, %0 : (!m, !m) -> !m
    %18 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %17 : !m
    } : !m1
    %19 = marble.matmul %17, %0 : (!m, !m) -> !m
    %20 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %19 : !m
    } : !m1
    %21 = marble.matmul %1, %3, %5, %7, %9, %12, %14, %16, %18, %20 : (!m1, !m1, !m1, !m1, !m1, !m1, !m1, !m1, !m1, !m1) -> !m1
    marble.return %21 : !m1
  }
}

// CHECK: 577 order-steps
