// --marble-verify-normal refuses a result that a rule of the table still applies to, naming
// the first rule that does and the term. The pytest counterpart runs it over every normal form of the corpus.
// RUN: marble-opt %s -split-input-file --marble-unfold --marble-verify-normal -verify-diagnostics

// expected-error@+2 {{is not a normal form: the rule `pinned-sum collapse` applies to a comprehension of sum $1 : Range N. [$i == $1] * [$1 == $j]}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 == $j]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// The rule's side condition holds here, so the rule applies.
// expected-error@+2 {{is not a normal form: the rule `distribution` applies to}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"($i + $j) * ($i + 1)">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// A co-factor of one side, one factor and a sum, over a closed summand (c·1 is c, whose summands kept distribution
// from lowering the order's mixed weight): scale extraction's first.
// expected-error@+2 {{is not a normal form: the rule `scale extraction` applies to}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"($i + $j + 1) * (N - 1 - $i)">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}

// -----

// The term is found under a sum of matrices too, not only at the result.
!m = !marble.matrix<["N"], ["N"]>
// expected-error@+2 {{is not a normal form: the rule `distribution` applies to}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"($i + $j) * ($i + 1)">) : !m
  %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
  %2 = marble.add %0, %1 : (!m, !m) -> !m
  marble.return %2 : !m
}
