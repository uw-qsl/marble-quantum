// A constant power past any number is an atom: 9^9^9 is 3^774840978,
// kept so, never refused for its exponent's size, and its text reads back to itself; a size 2^(2^30) is at least 1.
// RUN: marble-opt %s | FileCheck %s
// RUN: marble-opt %s | marble-opt | FileCheck %s

// CHECK: marble.a = #marble.poly<"3^774840978">
// CHECK-SAME: marble.b = #marble.poly<"N * 2^(-1267650600228229401496703205376)">
module attributes {marble.a = #marble.poly<"9^9^9">, marble.b = #marble.poly<"N * 2^(-(2^100))">} {}
