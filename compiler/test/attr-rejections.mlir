// Every rejection of the text form is an MLIR diagnostic at the attribute's location.
//
// RUN: marble-opt %s -split-input-file -verify-diagnostics

// Malformed text.
// expected-error@+1 {{#marble.poly: expected an operand, found the end of the text}}
module attributes {marble.a = #marble.poly<"N +">} {}

// -----

// expected-error@+1 {{#marble.poly: unexpected character '!'}}
module attributes {marble.a = #marble.poly<"N ! 2">} {}

// -----

// An unknown operation name.
// expected-error@+1 {{#marble.poly: unknown operation 'ceil'}}
module attributes {marble.a = #marble.poly<"ceil(N)">} {}

// -----

// A var path that is not a list of positive integers.
// expected-error@+1 {{#marble.poly: the path of $j is not a list of positive integers}}
module attributes {marble.a = #marble.poly<"$j.0">} {}

// -----

// A parameter's power whose exponent the reader cannot decide nonnegative on the domain (a prime's is Laurent).
// expected-error@+1 {{#marble.poly: cannot decide -M + N >= 0 on the domain {}}}
module attributes {marble.a = #marble.poly<"d^(N - M)">} {}

// -----

// Over the budget: an expansion past the nodes budget. (A constant power past any number is an atom, never refused for
// its size: 9^9^9 reads as 3^774840978, attr-atoms.mlir.)
// expected-error@+1 {{#marble.poly: a power has C(2002, 2) terms, more than 100000 nodes (the budget)}}
module attributes {marble.a = #marble.poly<"(N + M + 1)^2000">} {}

// -----

// The wrong kind of value.
// expected-error@+1 {{#marble.int needs an integer, not N}}
module attributes {marble.a = #marble.int<"N">} {}

// -----

// expected-error@+1 {{#marble.rat needs a rational number, not 2^n}}
module attributes {marble.a = #marble.rat<"2^n">} {}
