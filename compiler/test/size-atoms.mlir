// A size past any number is an atom, decided at least 1, not refused for having too many bits: 2 ^ (2 ^ 30) is
// accepted; a table of 2 ^ (2 ^ 30) indices with one entry has too few, said so; and one of 2 ^ (2 ^ 30) - 1 is a
// constant past any number, not a size that is no integer.
//
// RUN: marble-opt %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK: marble.comp "x", "y"
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["2 ^ (2 ^ 30)"], ["1"]>
  marble.return %0 : !marble.matrix<["2 ^ (2 ^ 30)"], ["1"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{has 1 entries, fewer than the indices of '!marble.shape<["2 ^ 2 ^ 30"]>'}}
  marble.table @t : index ["2 ^ (2 ^ 30)"] = ["1"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{has the size 2 ^ 2 ^ 30 - 1, a constant past any number not decided larger than its 1 entries}}
  marble.table @t : index ["2 ^ (2 ^ 30) - 1"] = ["1"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
