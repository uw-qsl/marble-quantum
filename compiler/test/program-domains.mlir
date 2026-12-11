// Two programs in one MLIR context, on different domains, each the only program of its module, get their own answers.
// A size's canonical form is the domain's. On n >= 1, 2 ^ (n - 1) * 2 is 2 ^ n; on n >= 0
// the index power 2 ^ (n - 1) is 0 at n = 0, an atom, and the shapes differ.
// RUN: marble-opt %s -verify-diagnostics

module {
  module {
    marble.program "n >= 1" {
      %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      %1 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["2 ^ (n - 1) * 2"], ["2 ^ n"]>
      %2 = marble.add %0, %1 : (!marble.matrix<["2 ^ n"], ["2 ^ n"]>, !marble.matrix<["2 ^ (n - 1) * 2"], ["2 ^ n"]>) -> !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      marble.return %2 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    }
  }

  module {
    marble.program "n >= 0" {
      %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      %1 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["2 ^ (n - 1) * 2"], ["2 ^ n"]>
      // expected-error@+1 {{adds terms of different shapes}}
      %2 = marble.add %0, %1 : (!marble.matrix<["2 ^ n"], ["2 ^ n"]>, !marble.matrix<["2 ^ (n - 1) * 2"], ["2 ^ n"]>) -> !marble.matrix<["2 ^ n"], ["2 ^ n"]>
      marble.return %2 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    }
  }
}
