// The same for a size that is not affine, Range (m * n - 3): the box's first point, m = n = 0, is not
// in the domain; the witness is the first point that is, and the denominator m * n - 1 is proved from the size.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / (m * n - 1)", {{.*}}"state": "proved"
// CHECK: "site": "1 / ((m * n - 3) div 2)", {{.*}}"state": "witnessed", "path": null, "witness": {"m": "1", "n": "4"}
!m = !marble.matrix<["m * n - 3"], ["m * n - 3"]>
module {
  marble.program "m >= 0, n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / (m * n - 1)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"1 / ((m * n - 3) div 2)">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
