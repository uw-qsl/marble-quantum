// Consts and tables are symbols of the program, which is their symbol table: MLIR's own
// verification rejects a name declared twice, in either order and across the two kinds, a const or table outside a
// program is refused, and the verifier's lookup of a name in a formula goes through the symbol table, so it finds the
// declaration wherever it stands in the program and takes the nearest program's. The references are formulas' text
// (@c, @vel[$x]), not symbol-reference attributes: the language server reaches the declarations, not these uses.
// RUN: marble-opt %s -split-input-file -verify-diagnostics

marble.program "N >= 1" {
  // expected-note@+1 {{see existing symbol definition here}}
  marble.table @vel : index ["3"] = ["1", "-1", "0"]
  // expected-error@+1 {{redefinition of symbol named 'vel'}}
  marble.table @vel : index ["3"] = ["0", "0", "0"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-note@+1 {{see existing symbol definition here}}
  marble.const @c
  // expected-error@+1 {{redefinition of symbol named 'c'}}
  marble.table @c : index ["3"] = ["1", "-1", "0"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-note@+1 {{see existing symbol definition here}}
  marble.table @c : scalar ["1"] = ["1"]
  // expected-error@+1 {{redefinition of symbol named 'c'}}
  marble.const @c
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-note@+1 {{see existing symbol definition here}}
  marble.const @c
  // expected-error@+1 {{redefinition of symbol named 'c'}}
  marble.const @c
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A const or table is the program's: not in a binder's body, and not outside a program.
marble.program "N >= 1" {
  %0 = marble.sum "k" : !marble.shape<["2"]> {
    // expected-error@+1 {{'marble.const' op expects parent op 'marble.program'}}
    marble.const @c
    %1 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
    marble.yield %1 : !marble.matrix<["N"], ["N"]>
  } : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

module {
  // expected-error@+1 {{'marble.table' op expects parent op 'marble.program'}}
  marble.table @t : index ["1"] = ["0"]
}

// -----

// A name is a const or a table of the right sort and arity, not any symbol: a const named where a table is read, and
// the reverse.
marble.program "N >= 1" {
  marble.const @c
  // expected-error@+1 {{the body names @c, which is not a declared index table over 1 axes}}
  %0 = marble.comp "x", "y" (#marble.scalar<"@c[$x]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  marble.table @t : index ["3"] = ["1", "-1", "0"]
  // expected-error@+1 {{the body names @t, which is not a declared const}}
  %0 = marble.comp "x", "y" (#marble.scalar<"@t * [$x == $y]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
