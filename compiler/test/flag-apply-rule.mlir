// --marble-apply-rule='rule="..."' names a rule of the table; an unknown name, and the default
// (no name), are errors listing the rules. The rules' own cases are under rules/.
// RUN: marble-opt %s -split-input-file --marble-apply-rule='rule="no such rule"' -verify-diagnostics
// RUN: not marble-opt %s --marble-apply-rule 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: not marble-opt %s --marble-apply-rule='rule="Entry sum"' 2>&1 | FileCheck %s --check-prefix=CASE

// DEFAULT: error: 'marble.program' op has no rule ``: the rules are bitwise brackets, diagonal factors, entry sum
// CASE: error: 'marble.program' op has no rule `Entry sum`: the rules are bitwise brackets, diagonal factors, entry sum

// expected-error@+1 {{has no rule `no such rule`: the rules are bitwise brackets, diagonal factors, entry sum, image extraction, matrix distribution, identity removal, pinned-sum collapse, inner-sum product, scale split, side cut, sum lifting, distribution, exponential split, constant extraction, scale extraction, Kronecker split, index-map extraction, sum narrowing, scale floating, selector pushing, interchange, sum sinking}}
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
