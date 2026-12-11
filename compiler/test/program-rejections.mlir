// The verifier's rejections, each a diagnostic at its operation.
// RUN: marble-opt %s -split-input-file -verify-diagnostics

marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.add %0, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  // expected-error@+1 {{has an operand made by marble.add itself and used only here: the term is flattened}}
  %2 = marble.add %1, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %2 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N + 1"], ["N"]>
  // expected-error@+1 {{adds terms of different shapes}}
  %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N + 1"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %2 : !marble.matrix<["N"], ["N"]>
}

// -----

// Sizes compare as formulas on the domain: (N + 1) - 1 is N.
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["(N + 1) - 1"], ["N"]>
  %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["(N + 1) - 1"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %2 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["3"]>
  // expected-error@+1 {{the columns are not the next rows}}
  %1 = marble.matmul %0, %0 : (!marble.matrix<["N"], ["3"]>, !marble.matrix<["N"], ["3"]>) -> !marble.matrix<["N"], ["3"]>
  marble.return %1 : !marble.matrix<["N"], ["3"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{the body reads $z, which no enclosing binder binds}}
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $z]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{the body reads $x with a path its 1 axes do not have}}
  %0 = marble.comp "x", "y" (#marble.scalar<"$x.2">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{a size: 1 / 2 is not an index formula}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["1 / 2"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{a table's entry: 1 / 2 is not an index formula}}
  marble.table @t : index ["2"] = ["1", "1 / 2"]
}

// -----

marble.program "N >= 1" {
  marble.table @w : scalar ["3"] = ["1", "2", "3"]
  // expected-error@+1 {{the body names @w, which is not a declared index table over 1 axes}}
  %0 = marble.comp "x", "y" (#marble.scalar<"@w[$x]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{has 2 entries, fewer than the indices of '!marble.shape<["3"]>'}}
  marble.table @t : index ["3"] = ["1", "2"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{a size reads only parameters, not $x}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["$x"], ["N"]>
  marble.return %0 : !marble.matrix<["$x"], ["N"]>
}

// -----

// expected-error@+1 {{has the domain "N >=": domain constraint 'N >=' is not 'expression >= integer'}}
marble.program "N >=" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A domain's constraint on an expression reads the program's parameters only.
// expected-error@+1 {{the domain's constraint k - 1 >= 1 reads k, which is not a parameter of the program}}
marble.program "N >= 1, k - 1 >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// expected-error@+1 {{the domain's constraint $x - 1 >= 0 reads $x, which no enclosing binder binds}}
marble.program "N >= 1, $x - 1 >= 0" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A program's and a binder's bodies hold only marble operations (a module in a program held another
// program, which unfold read as part of the first).
marble.program "N >= 1" {
  // expected-error@+1 {{holds only marble operations}}
  builtin.module {
  }
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A const's and a table's names are identifiers, which the read-back can name.
marble.program "N >= 1" {
  // expected-error@+1 {{the const "a b" is not an identifier}}
  marble.const @"a b"
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A sum whose body has no terminator: a diagnostic, not an assertion.
marble.program "N >= 1" {
  %1 = marble.sum "k" : !marble.shape<["2"]> {
    // expected-error@+1 {{block with no terminator}}
    %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  } : !marble.matrix<["N"], ["N"]>
  marble.return %1 : !marble.matrix<["N"], ["N"]>
}

// -----

// A yield written generically with no operand: the yield's diagnostic, before the sum reads its
// type.
marble.program "N >= 1" {
  %1 = marble.sum "k" : !marble.shape<["2"]> {
    // expected-error@+1 {{requires a single operand}}
    "marble.yield"() : () -> ()
  } : !marble.matrix<["N"], ["N"]>
  marble.return %1 : !marble.matrix<["N"], ["N"]>
}

// -----

// A binder's body binds no block argument: its variable is a name the formulas read.
marble.program "N >= 1" {
  // expected-error@+1 {{should have no arguments}}
  %1 = marble.sum "k" : !marble.shape<["2"]> {
  ^bb0(%a: !marble.matrix<["N"], ["N"]>):
    marble.yield %a : !marble.matrix<["N"], ["N"]>
  } : !marble.matrix<["N"], ["N"]>
  marble.return %1 : !marble.matrix<["N"], ["N"]>
}

// -----

// A program is a module's, not another program's.
marble.program "N >= 1" {
  // expected-error@+1 {{expects parent op 'builtin.module'}}
  marble.program "M >= 1" {
    %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["M"], ["M"]>
    marble.return %0 : !marble.matrix<["M"], ["M"]>
  }
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// The refusal from deciding an explicit high-degree size is reported at the size. (A size
// 2 ^ (2 ^ 30) is decided at least 1, its power being an atom: attr-atoms.mlir.)
marble.program "N >= 1" {
  // expected-error@+1 {{cannot decide that the size N ^ 5000 - 3 * N + 1 is at least 1: a polynomial of degree 5000 in one parameter, more than 4096 (the budget)}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N ^ 5000 - 3 * N + 1"], ["1"]>
  marble.return %0 : !marble.matrix<["N ^ 5000 - 3 * N + 1"], ["1"]>
}

// -----

// A size below 1 everywhere on the domain; one below 1 only at some points of the box of minima may be at least 1 on
// the program's domain, which the box contains, and is not rejected.
marble.program "N >= 1" {
  // expected-error@+1 {{has the size 0 - 1, which is below 1 everywhere on the program's domain}}
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N - 5"], ["0 - 1"]>
  marble.return %0 : !marble.matrix<["N - 5"], ["0 - 1"]>
}

// -----

// More entries than indices: the count, below them, is named.
marble.program "N >= 1" {
  // expected-error@+1 {{has 4 entries for 3 indices}}
  marble.table @t : index ["3"] = ["1", "2", "0", "1"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// One size of 16 million bits: the count past the entries is not printed, which keeps the diagnostic short.
marble.program "N >= 1" {
  // expected-error@+1 {{has 1 entries, fewer than the indices of '!marble.shape<["2 ^ 16000000"]>'}}
  marble.table @t : index ["2 ^ 16000000"] = ["1"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A table's entries count its indices exactly: 2^32 times 2^32 wrapped to 0 in 64 bits. The product
// is counted only until it passes the entries.
marble.program "N >= 1" {
  // expected-error@+1 {{has 0 entries, fewer than the indices of '!marble.shape<["4294967296", "4294967296"]>'}}
  marble.table @t : index ["4294967296", "4294967296"] = []
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{has the size N, where a table's sizes are integers}}
  marble.table @t : index ["N"] = []
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A table's entry reads no variable and no table, and a const only in a scalar table (a const is a scalar
// formula, so the reader rejects one in an index table first).
marble.program "N >= 1" {
  // expected-error@+1 {{has the entry $x: an entry reads no variable and no table, and a const only in a scalar table}}
  marble.table @t : index ["1"] = ["$x"]
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// Every result type's sizes read only parameters, a swap's too.
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["2"]>
  // expected-error@+1 {{a size reads only parameters, not $z - $z + N}}
  %1 = marble.transpose %0 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["$z - $z + N"]>
  marble.return %1 : !marble.matrix<["2"], ["$z - $z + N"]>
}

// -----

// A parameter is one the program's domain names, every one (the front end names each, with 0 as the least).
marble.program "N >= 1" {
  // expected-error@+1 {{the body reads M, which is not a parameter of the program}}
  %0 = marble.comp "x", "y" (#marble.scalar<"M">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A binder's name is an identifier ("", "x y").
marble.program "N >= 1" {
  // expected-error@+1 {{the row variable "" is not an identifier}}
  %0 = marble.comp "", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

marble.program "N >= 1" {
  // expected-error@+1 {{the variable "x y" is not an identifier}}
  %1 = marble.sum "x y" : !marble.shape<["2"]> {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
    marble.yield %0 : !marble.matrix<["N"], ["N"]>
  } : !marble.matrix<["N"], ["N"]>
  marble.return %1 : !marble.matrix<["N"], ["N"]>
}

// -----

// A binder's variable is none an enclosing binder binds (%5, made outside the inner Σ and read
// inside it, took the inner's $a in the normal form and the outer's by the verifier, a circuit of another matrix).
marble.program "N >= 0" {
  %4 = marble.sum "a" : !marble.shape<["2"]> {
    %5 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : !marble.matrix<["2"], ["2"]>
    // expected-error@+1 {{binds "a", which an enclosing binder binds}}
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %2 = marble.comp "i", "j" (#marble.scalar<"$i + $j + 10 * $a">) : !marble.matrix<["2"], ["2"]>
      %3 = marble.matmul %5, %2 : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2"], ["2"]>
      marble.yield %3 : !marble.matrix<["2"], ["2"]>
    } : !marble.matrix<["2"], ["2"]>
    marble.yield %0 : !marble.matrix<["2"], ["2"]>
  } : !marble.matrix<["2"], ["2"]>
  marble.return %4 : !marble.matrix<["2"], ["2"]>
}

// -----

marble.program "N >= 0" {
  %1 = marble.dsum "a" : !marble.shape<["2"]> {
    // expected-error@+1 {{binds "a", which an enclosing binder binds}}
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %2 = marble.comp "i", "j" (#marble.scalar<"$a">) : !marble.matrix<["2"], ["2"]>
      marble.yield %2 : !marble.matrix<["2"], ["2"]>
    } : !marble.matrix<["2"], ["2"]>
    marble.yield %0 : !marble.matrix<["2"], ["2"]>
  } : !marble.matrix<["2", "2"], ["2", "2"]>
  marble.return %1 : !marble.matrix<["2", "2"], ["2", "2"]>
}

// -----

// A module is one program, with its own Context.
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  }
  // expected-error@+1 {{follows another marble.program: a module holds one marble.program}}
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  }
}

// -----

// A comprehension's row or column is none an enclosing binder binds, as a family's variable
// (a row named as an enclosing family's variable read as the family in the normal form's rules and order).
marble.program "N >= 0" {
  %0 = marble.sum "i" : !marble.shape<["2"]> {
    // expected-error@+1 {{binds "i", which an enclosing binder binds}}
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.yield %1 : !marble.matrix<["2"], ["2"]>
  } : !marble.matrix<["2"], ["2"]>
  marble.return %0 : !marble.matrix<["2"], ["2"]>
}

// -----

marble.program "N >= 0" {
  %0 = marble.dsum "b" : !marble.shape<["2"]> {
    // expected-error@+1 {{binds "b", which an enclosing binder binds}}
    %1 = marble.comp "a", "b" (#marble.scalar<"[$a == $b]">) : !marble.matrix<["2"], ["2"]>
    marble.yield %1 : !marble.matrix<["2"], ["2"]>
  } : !marble.matrix<["2", "2"], ["2", "2"]>
  marble.return %0 : !marble.matrix<["2", "2"], ["2", "2"]>
}

// -----

// Equivalent natural powers are one shape, even where the compact forms have different outer exponents.
!m = !marble.matrix<["N"], ["(N - 1) ^ 200"]>
!m1 = !marble.matrix<["((N - 1) ^ 100) ^ 2"], ["N"]>
!m2 = !marble.matrix<["N"], ["N"]>
marble.program "N >= 2" {
  %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !m
  %1 = marble.comp "i", "j" (#marble.scalar<"1">) : !m1
  %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
  marble.return %2 : !m2
}
