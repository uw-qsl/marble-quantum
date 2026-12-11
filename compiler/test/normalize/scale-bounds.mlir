// A scale whose factor holds a power of a sum under an operation the canonical form opens up (shifts,
// div, conj and a sum's binder each stay one term in as_powers' bounds; a refused canonical form ends compilation.
// The factor is kept as written.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// a shift
!m = !marble.matrix<["a"], ["a"]>
module {
  marble.program "a >= 1, b >= 1, c >= 1, d >= 1, e >= 1, f >= 1, g >= 1, h >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.scale (#marble.scalar<"(a + b + c + d + e + f + g + h << 1) ^ 14 + 1">) %0 : !m
    marble.return %1 : !m
  }
}

// -----
// conj, at a branch cut so that it stays one node (conj of a real sum is the sum, pushed to the leaves)
!m = !marble.matrix<["a"], ["a"]>
module {
  marble.program "a >= 1, b >= 1, c >= 1, d >= 1, e >= 1, f >= 1, g >= 1, h >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.scale (#marble.scalar<"conj(sqrt(a - b + c - d + e - f + g - h)) ^ 14 + 1">) %0 : !m
    marble.return %1 : !m
  }
}

// -----
// a sum's binder
!m = !marble.matrix<["a"], ["a"]>
module {
  marble.program "a >= 1, b >= 1, c >= 1, d >= 1, e >= 1, f >= 1, g >= 1, h >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.scale (#marble.scalar<"(sum $1 : Range a. (a + b + c + d + e + f + g + h) * $1) ^ 14 + 1">) %0 : !m
    marble.return %1 : !m
  }
}

// CHECK: #f1 = #marble.scalar<"(a + b + c + d + e + f + g + h << 1) ^ 14 + 1">
// CHECK: marble.scale (#f1)
// CHECK: #f1 = #marble.scalar<"conj(sqrt(a - b + c - d + e - f + g - h)) ^ 14 + 1">
// CHECK: marble.scale (#f1)
// CHECK: #f1 = #marble.scalar<"(sum $1 : Range a. (a + b + c + d + e + f + g + h) * $1) ^ 14 + 1">
// CHECK: marble.scale (#f1)
