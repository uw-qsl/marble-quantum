// X0 = 2 * [i <= j]; X(k+1) = Xk @ Xk, forty times: the dev check compares values that are 3^(2^k) and
// (x + 1)^2 against x^2 + 1 for x = 3^(2^j). Built as numbers, they would not fit at k = 30;
// as leaves with multiplicities the check reads none, and the program normalizes in the dev and asan builds as it does in
// release. The chain is shared, so the unfolded program is forty matmuls of two uses of one value.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// RUN: %if faults %{ not env MARBLE_COMPILER_FAULT=flatten-shared marble-opt %s --marble-unfold 2>&1 | FileCheck %s --check-prefix=FAULT %}

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.scale (#marble.scalar<"2">) %0 : !m
    %2 = marble.matmul %1, %1 : (!m, !m) -> !m
    %3 = marble.matmul %2, %2 : (!m, !m) -> !m
    %4 = marble.matmul %3, %3 : (!m, !m) -> !m
    %5 = marble.matmul %4, %4 : (!m, !m) -> !m
    %6 = marble.matmul %5, %5 : (!m, !m) -> !m
    %7 = marble.matmul %6, %6 : (!m, !m) -> !m
    %8 = marble.matmul %7, %7 : (!m, !m) -> !m
    %9 = marble.matmul %8, %8 : (!m, !m) -> !m
    %10 = marble.matmul %9, %9 : (!m, !m) -> !m
    %11 = marble.matmul %10, %10 : (!m, !m) -> !m
    %12 = marble.matmul %11, %11 : (!m, !m) -> !m
    %13 = marble.matmul %12, %12 : (!m, !m) -> !m
    %14 = marble.matmul %13, %13 : (!m, !m) -> !m
    %15 = marble.matmul %14, %14 : (!m, !m) -> !m
    %16 = marble.matmul %15, %15 : (!m, !m) -> !m
    %17 = marble.matmul %16, %16 : (!m, !m) -> !m
    %18 = marble.matmul %17, %17 : (!m, !m) -> !m
    %19 = marble.matmul %18, %18 : (!m, !m) -> !m
    %20 = marble.matmul %19, %19 : (!m, !m) -> !m
    %21 = marble.matmul %20, %20 : (!m, !m) -> !m
    %22 = marble.matmul %21, %21 : (!m, !m) -> !m
    %23 = marble.matmul %22, %22 : (!m, !m) -> !m
    %24 = marble.matmul %23, %23 : (!m, !m) -> !m
    %25 = marble.matmul %24, %24 : (!m, !m) -> !m
    %26 = marble.matmul %25, %25 : (!m, !m) -> !m
    %27 = marble.matmul %26, %26 : (!m, !m) -> !m
    %28 = marble.matmul %27, %27 : (!m, !m) -> !m
    %29 = marble.matmul %28, %28 : (!m, !m) -> !m
    %30 = marble.matmul %29, %29 : (!m, !m) -> !m
    %31 = marble.matmul %30, %30 : (!m, !m) -> !m
    %32 = marble.matmul %31, %31 : (!m, !m) -> !m
    %33 = marble.matmul %32, %32 : (!m, !m) -> !m
    %34 = marble.matmul %33, %33 : (!m, !m) -> !m
    %35 = marble.matmul %34, %34 : (!m, !m) -> !m
    %36 = marble.matmul %35, %35 : (!m, !m) -> !m
    %37 = marble.matmul %36, %36 : (!m, !m) -> !m
    %38 = marble.matmul %37, %37 : (!m, !m) -> !m
    %39 = marble.matmul %38, %38 : (!m, !m) -> !m
    %40 = marble.matmul %39, %39 : (!m, !m) -> !m
    %41 = marble.matmul %40, %40 : (!m, !m) -> !m
    marble.return %41 : !m
  }
}

// CHECK: #f1 = #marble.scalar<"2 ^ 1099511627776">
// CHECK: marble.program "N >= 1"
// CHECK: marble.matmul %39, %39
// CHECK-NEXT: marble.scale
// CHECK-NEXT: marble.return
// FAULT: {{order-shared\.mlir:[0-9]+:[0-9]+}}: error: error.internal: MARBLE found a compiler fault during flattening matrix operands.
// FAULT-NEXT: Your program is not at fault. Please report the smallest program that still shows the fault
