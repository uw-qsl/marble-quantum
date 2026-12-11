// --marble-pieces leaves the program as it is, remark or not.
// RUN: marble-opt %s > %t.first
// RUN: marble-opt %s --marble-pieces 2> /dev/null > %t.second
// RUN: diff %t.first %t.second

marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"(2 ^ $i) * $j">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
}
