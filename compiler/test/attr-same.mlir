// Two spellings of one polynomial are one attribute: the storage key is the value's id.
// RUN: marble-opt %s --marble-test-same-attr -split-input-file -verify-diagnostics

// expected-remark@+1 {{same}}
module attributes {marble.a = #marble.poly<"(N + 1)^2 - N">, marble.b = #marble.poly<"N^2 + N + 1">} {}

// -----

// expected-remark@+1 {{different}}
module attributes {marble.a = #marble.poly<"N^2 + N">, marble.b = #marble.poly<"N^2 + N + 1">} {}

// -----

// expected-remark@+1 {{same}}
module attributes {marble.a = #marble.poly<"12^n">, marble.b = #marble.poly<"4^n * 3^n">} {}

// -----

// The kind is part of the attribute: 5 as an int and as a poly are two attributes.
// expected-remark@+1 {{different}}
module attributes {marble.a = #marble.int<"5">, marble.b = #marble.poly<"5">} {}
