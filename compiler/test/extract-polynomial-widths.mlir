// Index-map extraction takes a part only where its width's qubits are polynomial in the comprehension's (IndexParts.cpp,
// polynomialInExtents): no parameter the width's exponents read is one the extents read only
// outside their exponents, and no exponent is a constant past any number. Else the new axis would have exponentially
// more qubits than the comprehension: (2^i) xor j on Range N makes N - 1 where it has log N.
// RUN: marble-opt %s -split-input-file --marble-normalize=enforce-termination-order=true | FileCheck %s
// The brackets compare with <: an equation such as [(i·2^(n − 1)) xor j = 3] is a pin of j solved (isolatedPin),
// which no index map is extracted from.

// A width of 2^(2n - 1): the extents' 2^n squared, an axis.
// CHECK: !marble.matrix<["2 ^ n"], ["2 ^ (n - 1) * (2 ^ n - 1) + 1"]>
// CHECK: marble.program "n >= 1"
// CHECK: marble.comp "i", "j"
// CHECK: marble.comp "i", "j"
!m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i * 2 ^ (n - 1)) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A width of 2^(n^2): n^2 qubits where the comprehension has n, polynomial, an axis.
// CHECK: !marble.matrix<["2 ^ n"], ["2 ^ (n ^ 2 - n) * (2 ^ n - 1) + 1"]>
// CHECK: marble.program "n >= 2"
// CHECK: marble.comp "i", "j"
!m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
module {
  marble.program "n >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i * 2 ^ (n * n - n)) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A width of N 2^(2^100): a constant past any number, no axis.
// CHECK: marble.program "N >= 2"
// CHECK-NOT: marble.matmul
// CHECK: marble.return
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i * 2 ^ (2 ^ 100)) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A width of 2^(N - 1) on Range N, no axis ((2^i) xor j).
// CHECK: marble.program "N >= 3"
// CHECK-NOT: marble.matmul
// CHECK: marble.return
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[(2 ^ $i) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A polynomial map on Range N, an axis of (N - 1)^2 + 1 values (a linear one, 3 i + 1, is bare, an axis times a
// number: no map).
// CHECK: !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK: marble.program "N >= 4"
// CHECK: marble.comp "i", "j"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i * $i + 1) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A width of 2^n on Range (N + 1): no extent reads n, so the width is an axis.
// CHECK: !marble.matrix<["N + 1"], ["2 ^ n"]>
// CHECK: marble.program "N >= 1, n >= 1"
// CHECK: marble.comp "i", "j"
!m = !marble.matrix<["N + 1"], ["N + 1"]>
module {
  marble.program "N >= 1, n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[(($i + 3) mod 2 ^ n) xor $j < 1]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A width of (N - 1) 2^N + 1 on Range N, the part writing 2^N: N qubits where the comprehension has log N, no axis.
// CHECK: marble.program "N >= 5"
// CHECK-NOT: marble.matmul
// CHECK: marble.return
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 5" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i * 2 ^ N) xor $j < 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// A product whose ends' exponents cancel in its width: (2^N + i^2) · 2 on Range N runs from 2^(N + 1) to
// 2 (2^N + (N - 1)^2), a width of 2 (N - 1)^2 + 1 that reads no exponent, so the width is read by value and the part
// is an axis, as the same part written expanded is (the next case).
// CHECK: !marble.matrix<["N"], ["2 * N ^ 2 + 3 - 4 * N"]>
// CHECK: marble.program "N >= 4"
// CHECK: marble.matmul
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[((2 ^ N + $i ^ 2) * 2) xor $j < 2 ^ (N + 1) + 3]">) : !m
    marble.return %0 : !m
  }
}

// -----

// The same part written expanded, 2^(N + 1) + 2 i^2: the same width, an axis.
// CHECK: !marble.matrix<["N"], ["2 * N ^ 2 + 3 - 4 * N"]>
// CHECK: marble.program "N >= 4"
// CHECK: marble.matmul
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 4" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[(2 ^ (N + 1) + 2 * $i ^ 2) xor $j < 2 ^ (N + 1) + 3]">) : !m
    marble.return %0 : !m
  }
}
