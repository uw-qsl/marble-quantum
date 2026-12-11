// --marble-cut with no cut, or an empty one, changes nothing; one that is not a domain's text is refused with the
// reader's message; and the cut composes with normalization (the cut domain is the one the program ends on).
// RUN: marble-opt %s --marble-cut | FileCheck %s --check-prefix=EMPTY
// RUN: marble-opt %s --marble-cut='cut=""' | FileCheck %s --check-prefix=EMPTY
// RUN: not marble-opt %s --marble-cut='cut="N >= "' 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not marble-opt %s --marble-cut='cut="N > 8"' 2>&1 | FileCheck %s --check-prefix=NOT-A-MINIMUM
// RUN: not marble-opt %s --marble-cut='cut="N - 1 >= 8"' 2>&1 | FileCheck %s --check-prefix=AN-EXPRESSION
// RUN: not marble-opt %s --marble-cut='cut="N >= 3, N - 1 >= 8"' 2>&1 | FileCheck %s --check-prefix=AN-EXPRESSION
// RUN: marble-opt %s --marble-cut='cut="N >= 8"' --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s --check-prefix=NORMAL

// EMPTY: marble.program "N >= 1"
// MALFORMED: error: 'marble.program' op cannot read the cut "N >=": domain constraint 'N >=' is not 'expression >= integer'
// NOT-A-MINIMUM: error: 'marble.program' op cannot read the cut "N > 8": domain constraint 'N > 8' is not
// AN-EXPRESSION: error: 'marble.program' op cannot read the cut {{.*}}: a cut states minima only, `name >= integer`, not N - 1 >= 8
// NORMAL: marble.program "N >= 8"
// NORMAL: marble.comp
marble.program "N >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y] * 2">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
