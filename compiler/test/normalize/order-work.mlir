// u1 shape: X0 = [| (i + j) * (i + 1) |], X(k+1) = Xk @ Xk, 3 times. The dev check's comparisons of the
// termination order are numbers where the values are (a number is built once, and read from the pool after), and the
// order's work is a statistic of the pass (order-steps): 490 here, for the 975 terms the normalization made. A comparison
// that made the numbers, polynomials and terms of the values it shares again would cost several times more here.
//
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' --mlir-pass-statistics 2>&1 | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + $j) * ($i + 1)">) : !m
    %1 = marble.matmul %0, %0 : (!m, !m) -> !m
    %2 = marble.matmul %1, %1 : (!m, !m) -> !m
    %3 = marble.matmul %2, %2 : (!m, !m) -> !m
    marble.return %3 : !m
  }
}

// CHECK-DAG: 490 order-steps
// CHECK-DAG: 975 terms
