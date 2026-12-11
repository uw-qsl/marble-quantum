// Parsing canonicalizes.
// RUN: marble-opt %s | FileCheck %s

// CHECK: marble.a = #marble.poly<"N^2 + N + 1">
// CHECK-SAME: marble.b = #marble.poly<"2^(n + 1)">
// CHECK-SAME: marble.c = #marble.poly<"2^(2 * n) * 3^n">
// CHECK-SAME: marble.d = #marble.int<"5">
// CHECK-SAME: marble.e = #marble.rat<"-3/2">
// CHECK-SAME: marble.f = #marble.poly<"y^3 + x * y + x">
module attributes {
  marble.a = #marble.poly<"(N + 1)^2 - N">,
  marble.b = #marble.poly<"2 * 2^n">,
  marble.c = #marble.poly<"12^n">,
  marble.d = #marble.int<"2 + 3">,
  marble.e = #marble.rat<"-6/4">,
  marble.f = #marble.poly<"x + x * y + y^3">
} {}
