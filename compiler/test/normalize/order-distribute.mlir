// A matrix distribution over a wide sum: F @ (B1 + … + B80), eighty summands. The rule's two sides are compared
// by the termination order in the dev check; the order's work is a statistic of the pass (order-steps) and does not grow
// with the summands here (8 at 20, 40 and 80: the values are numbers). The gtest `Meter.ADistributionOfASharedFactor...`
// has the symbolic case: a shared factor of many parts, linear in the summands.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-unfold --marble-normalize='fork-check=false enforce-termination-order=true' --mlir-pass-statistics 2>&1 | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %b0 = marble.comp "i", "j" (#marble.scalar<"[$i + 1 == $j]">) : !m
    %b1 = marble.comp "i", "j" (#marble.scalar<"[$i + 2 == $j]">) : !m
    %b2 = marble.comp "i", "j" (#marble.scalar<"[$i + 3 == $j]">) : !m
    %b3 = marble.comp "i", "j" (#marble.scalar<"[$i + 4 == $j]">) : !m
    %b4 = marble.comp "i", "j" (#marble.scalar<"[$i + 5 == $j]">) : !m
    %b5 = marble.comp "i", "j" (#marble.scalar<"[$i + 6 == $j]">) : !m
    %b6 = marble.comp "i", "j" (#marble.scalar<"[$i + 7 == $j]">) : !m
    %b7 = marble.comp "i", "j" (#marble.scalar<"[$i + 8 == $j]">) : !m
    %b8 = marble.comp "i", "j" (#marble.scalar<"[$i + 9 == $j]">) : !m
    %b9 = marble.comp "i", "j" (#marble.scalar<"[$i + 10 == $j]">) : !m
    %b10 = marble.comp "i", "j" (#marble.scalar<"[$i + 11 == $j]">) : !m
    %b11 = marble.comp "i", "j" (#marble.scalar<"[$i + 12 == $j]">) : !m
    %b12 = marble.comp "i", "j" (#marble.scalar<"[$i + 13 == $j]">) : !m
    %b13 = marble.comp "i", "j" (#marble.scalar<"[$i + 14 == $j]">) : !m
    %b14 = marble.comp "i", "j" (#marble.scalar<"[$i + 15 == $j]">) : !m
    %b15 = marble.comp "i", "j" (#marble.scalar<"[$i + 16 == $j]">) : !m
    %b16 = marble.comp "i", "j" (#marble.scalar<"[$i + 17 == $j]">) : !m
    %b17 = marble.comp "i", "j" (#marble.scalar<"[$i + 18 == $j]">) : !m
    %b18 = marble.comp "i", "j" (#marble.scalar<"[$i + 19 == $j]">) : !m
    %b19 = marble.comp "i", "j" (#marble.scalar<"[$i + 20 == $j]">) : !m
    %b20 = marble.comp "i", "j" (#marble.scalar<"[$i + 21 == $j]">) : !m
    %b21 = marble.comp "i", "j" (#marble.scalar<"[$i + 22 == $j]">) : !m
    %b22 = marble.comp "i", "j" (#marble.scalar<"[$i + 23 == $j]">) : !m
    %b23 = marble.comp "i", "j" (#marble.scalar<"[$i + 24 == $j]">) : !m
    %b24 = marble.comp "i", "j" (#marble.scalar<"[$i + 25 == $j]">) : !m
    %b25 = marble.comp "i", "j" (#marble.scalar<"[$i + 26 == $j]">) : !m
    %b26 = marble.comp "i", "j" (#marble.scalar<"[$i + 27 == $j]">) : !m
    %b27 = marble.comp "i", "j" (#marble.scalar<"[$i + 28 == $j]">) : !m
    %b28 = marble.comp "i", "j" (#marble.scalar<"[$i + 29 == $j]">) : !m
    %b29 = marble.comp "i", "j" (#marble.scalar<"[$i + 30 == $j]">) : !m
    %b30 = marble.comp "i", "j" (#marble.scalar<"[$i + 31 == $j]">) : !m
    %b31 = marble.comp "i", "j" (#marble.scalar<"[$i + 32 == $j]">) : !m
    %b32 = marble.comp "i", "j" (#marble.scalar<"[$i + 33 == $j]">) : !m
    %b33 = marble.comp "i", "j" (#marble.scalar<"[$i + 34 == $j]">) : !m
    %b34 = marble.comp "i", "j" (#marble.scalar<"[$i + 35 == $j]">) : !m
    %b35 = marble.comp "i", "j" (#marble.scalar<"[$i + 36 == $j]">) : !m
    %b36 = marble.comp "i", "j" (#marble.scalar<"[$i + 37 == $j]">) : !m
    %b37 = marble.comp "i", "j" (#marble.scalar<"[$i + 38 == $j]">) : !m
    %b38 = marble.comp "i", "j" (#marble.scalar<"[$i + 39 == $j]">) : !m
    %b39 = marble.comp "i", "j" (#marble.scalar<"[$i + 40 == $j]">) : !m
    %b40 = marble.comp "i", "j" (#marble.scalar<"[$i + 41 == $j]">) : !m
    %b41 = marble.comp "i", "j" (#marble.scalar<"[$i + 42 == $j]">) : !m
    %b42 = marble.comp "i", "j" (#marble.scalar<"[$i + 43 == $j]">) : !m
    %b43 = marble.comp "i", "j" (#marble.scalar<"[$i + 44 == $j]">) : !m
    %b44 = marble.comp "i", "j" (#marble.scalar<"[$i + 45 == $j]">) : !m
    %b45 = marble.comp "i", "j" (#marble.scalar<"[$i + 46 == $j]">) : !m
    %b46 = marble.comp "i", "j" (#marble.scalar<"[$i + 47 == $j]">) : !m
    %b47 = marble.comp "i", "j" (#marble.scalar<"[$i + 48 == $j]">) : !m
    %b48 = marble.comp "i", "j" (#marble.scalar<"[$i + 49 == $j]">) : !m
    %b49 = marble.comp "i", "j" (#marble.scalar<"[$i + 50 == $j]">) : !m
    %b50 = marble.comp "i", "j" (#marble.scalar<"[$i + 51 == $j]">) : !m
    %b51 = marble.comp "i", "j" (#marble.scalar<"[$i + 52 == $j]">) : !m
    %b52 = marble.comp "i", "j" (#marble.scalar<"[$i + 53 == $j]">) : !m
    %b53 = marble.comp "i", "j" (#marble.scalar<"[$i + 54 == $j]">) : !m
    %b54 = marble.comp "i", "j" (#marble.scalar<"[$i + 55 == $j]">) : !m
    %b55 = marble.comp "i", "j" (#marble.scalar<"[$i + 56 == $j]">) : !m
    %b56 = marble.comp "i", "j" (#marble.scalar<"[$i + 57 == $j]">) : !m
    %b57 = marble.comp "i", "j" (#marble.scalar<"[$i + 58 == $j]">) : !m
    %b58 = marble.comp "i", "j" (#marble.scalar<"[$i + 59 == $j]">) : !m
    %b59 = marble.comp "i", "j" (#marble.scalar<"[$i + 60 == $j]">) : !m
    %b60 = marble.comp "i", "j" (#marble.scalar<"[$i + 61 == $j]">) : !m
    %b61 = marble.comp "i", "j" (#marble.scalar<"[$i + 62 == $j]">) : !m
    %b62 = marble.comp "i", "j" (#marble.scalar<"[$i + 63 == $j]">) : !m
    %b63 = marble.comp "i", "j" (#marble.scalar<"[$i + 64 == $j]">) : !m
    %b64 = marble.comp "i", "j" (#marble.scalar<"[$i + 65 == $j]">) : !m
    %b65 = marble.comp "i", "j" (#marble.scalar<"[$i + 66 == $j]">) : !m
    %b66 = marble.comp "i", "j" (#marble.scalar<"[$i + 67 == $j]">) : !m
    %b67 = marble.comp "i", "j" (#marble.scalar<"[$i + 68 == $j]">) : !m
    %b68 = marble.comp "i", "j" (#marble.scalar<"[$i + 69 == $j]">) : !m
    %b69 = marble.comp "i", "j" (#marble.scalar<"[$i + 70 == $j]">) : !m
    %b70 = marble.comp "i", "j" (#marble.scalar<"[$i + 71 == $j]">) : !m
    %b71 = marble.comp "i", "j" (#marble.scalar<"[$i + 72 == $j]">) : !m
    %b72 = marble.comp "i", "j" (#marble.scalar<"[$i + 73 == $j]">) : !m
    %b73 = marble.comp "i", "j" (#marble.scalar<"[$i + 74 == $j]">) : !m
    %b74 = marble.comp "i", "j" (#marble.scalar<"[$i + 75 == $j]">) : !m
    %b75 = marble.comp "i", "j" (#marble.scalar<"[$i + 76 == $j]">) : !m
    %b76 = marble.comp "i", "j" (#marble.scalar<"[$i + 77 == $j]">) : !m
    %b77 = marble.comp "i", "j" (#marble.scalar<"[$i + 78 == $j]">) : !m
    %b78 = marble.comp "i", "j" (#marble.scalar<"[$i + 79 == $j]">) : !m
    %b79 = marble.comp "i", "j" (#marble.scalar<"[$i + 80 == $j]">) : !m
    %s = marble.add %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11, %b12, %b13, %b14, %b15, %b16, %b17, %b18, %b19, %b20, %b21, %b22, %b23, %b24, %b25, %b26, %b27, %b28, %b29, %b30, %b31, %b32, %b33, %b34, %b35, %b36, %b37, %b38, %b39, %b40, %b41, %b42, %b43, %b44, %b45, %b46, %b47, %b48, %b49, %b50, %b51, %b52, %b53, %b54, %b55, %b56, %b57, %b58, %b59, %b60, %b61, %b62, %b63, %b64, %b65, %b66, %b67, %b68, %b69, %b70, %b71, %b72, %b73, %b74, %b75, %b76, %b77, %b78, %b79 : (!m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m) -> !m
    %r = marble.matmul %1, %s : (!m, !m) -> !m
    marble.return %r : !m
  }
}

// CHECK: 8 order-steps
// CHECK: 164 terms
