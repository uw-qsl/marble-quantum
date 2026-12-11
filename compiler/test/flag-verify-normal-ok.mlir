// --marble-verify-normal accepts what --marble-normalize wrote, and leaves the program as it is: the second print
// equals the first, and the check is idempotent.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true > %t.first
// RUN: marble-opt %t.first --marble-verify-normal > %t.second
// RUN: diff %t.first %t.second
// RUN: marble-opt %t.first --marble-verify-normal --marble-verify-normal --marble-pieces | diff %t.first -

marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $1) * ($1 + $j)">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
