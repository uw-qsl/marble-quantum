// A witness is a point of the program's domain, its irregular size constraints included: the core
// program's domain states the minima only, and Range (a - b) means a - b >= 1. The first point of the box, a = b = 0,
// is not in the domain, so the witness is the first one that is; and a site the sizes prove is proved from them.
// RUN: marble-opt %s --split-input-file --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / ((a - b) div 2)", {{.*}}"state": "witnessed", "path": null, "witness": {"a": "1", "b": "0"}
// CHECK: "site": "1 / (a - b)", {{.*}}"state": "proved"
!m = !marble.matrix<["a - b"], ["a - b"]>
module {
  marble.program "a >= 0, b >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ((a - b) div 2)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"1 / (a - b)">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
