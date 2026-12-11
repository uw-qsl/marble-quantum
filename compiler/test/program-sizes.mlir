// A shape's size is a size of the language: whole-number literals and parameters with +, -, *
// and c^m, as the front end reads one back.
// RUN: marble-opt %s -split-input-file -verify-diagnostics

marble.program "N >= 2, n >= 0, d >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N - 1", "2 ^ (n + 1) - 1"], ["N ^ 2", "d ^ (N * n)"]>
  marble.return %0 : !marble.matrix<["N - 1", "2 ^ (n + 1) - 1"], ["N ^ 2", "d ^ (N * n)"]>
}

// -----

// Index-map extraction made κ of A = v3 div N on Range N.
marble.program "N >= 1" {
  // expected-error@+1 {{has the size ((N - 1) div N) + 1, which is not a size: sizes are built from whole-number literals and parameters with +, -, *, c^m and s^k}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["(N - 1) div N + 1"], ["N"]>
  marble.return %0 : !marble.matrix<["(N - 1) div N + 1"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{has the size (N mod 2) + 1, which is not a size}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N mod 2 + 1"]>
  marble.return %0 : !marble.matrix<["N"], ["N mod 2 + 1"]>
}

// -----

// A polynomial's power is a size: inside an exponent, and as s^k, a size to a whole-number literal power
//
marble.program "N >= 2" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["(N - 1) ^ 2"], ["2 ^ ((N - 1) ^ 2)"]>
  marble.return %0 : !marble.matrix<["(N - 1) ^ 2"], ["2 ^ ((N - 1) ^ 2)"]>
}

// -----

// Not to an exponent that is not a whole-number literal: (N - 1) ^ N is no size, as c^m needs a literal or a parameter
// for c.
marble.program "N >= 2" {
  // expected-error@+1 {{has the size (N - 1) ^ N, which is not a size: sizes are built from whole-number literals and parameters with +, -, *, c^m and s^k}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["(N - 1) ^ N"], ["1"]>
  marble.return %0 : !marble.matrix<["(N - 1) ^ N"], ["1"]>
}

// -----

marble.program "n >= 0" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["1"], ["1"]>
  // expected-error@+1 {{has the size 2 ^ 2 ^ n, which is not a size}}
  %1 = marble.transpose %0 : !marble.matrix<["1"], ["1"]> -> !marble.matrix<["2 ^ 2 ^ n"], ["1"]>
  marble.return %1 : !marble.matrix<["2 ^ 2 ^ n"], ["1"]>
}
