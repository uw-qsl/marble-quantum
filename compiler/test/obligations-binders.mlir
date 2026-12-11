// A formula's own sum or product is opened into a fresh variable of the scope, and the name is never one the scope holds
// here the comprehension's own row variable is called b0, so a sum must not read as 1 / (b0 + 1 - b0).
// The sum is opened as b1, internally; the messages and the report name it by its binder's kind and level, sum#1.
// The witness is where sum#1 + 1 = b0.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / (sum#1 + 1 - b0)", {{.*}}"state": "witnessed", "path": null, "witness": {"n": "2", "b0": "1", "sum#1": "0"}
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "b0", "j" (#marble.scalar<"sum $k : Range n. 1 / ($k + 1 - $b0)">) : !m
    marble.return %0 : !m
  }
}
