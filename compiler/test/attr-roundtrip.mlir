// Each attribute kind prints, parses and prints again to the same text, and marble-opt
// prints the same bytes in two processes.
// RUN: marble-opt %s > %t.first
// RUN: marble-opt %t.first > %t.second
// RUN: diff %t.first %t.second
// RUN: marble-opt %s > %t.again
// RUN: diff %t.first %t.again
// RUN: FileCheck %s < %t.first

// CHECK: marble.int = #marble.int<"-12">
// CHECK-SAME: marble.int_big = #marble.int<"123456789012345678901234567890">
// CHECK-SAME: marble.poly = #marble.poly<"N^2 - 2 * N + 1">
// CHECK-SAME: marble.poly_ops = #marble.poly<"isum[N]($1^2) + lookup[vel]($j.2) + mod($i + 1, N)">
// CHECK-SAME: marble.poly_powers = #marble.poly<"3 * 2^n * d^L">
// CHECK-SAME: marble.rat = #marble.rat<"-3/4">
module attributes {
  marble.int = #marble.int<"-12">,
  marble.int_big = #marble.int<"123456789012345678901234567890">,
  marble.poly = #marble.poly<"N^2 - 2 * N + 1">,
  marble.poly_ops = #marble.poly<"mod($i + 1, N) + lookup[vel]($j.2) + isum[N]($1^2)">,
  marble.poly_powers = #marble.poly<"3 * 2^n * d^L">,
  marble.rat = #marble.rat<"-3/4">
} {}
