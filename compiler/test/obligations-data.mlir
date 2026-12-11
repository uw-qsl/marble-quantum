// A scalar table whose entries are all nonzero does not make its lookup nonzero where the index leaves the table: a
// lookup outside is 0. With the data given (eval), 1 / w[i] over Range n is witnessed at the
// first index past the table, while 1 / w[i mod 3] is proved.
// RUN: marble-opt %s --marble-obligations='exploratory=true data=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / w[i]", {{.*}}"state": "witnessed", "path": null, "witness": {"n": "4", "i": "3"}
// CHECK: "site": "1 / w[i mod 3]", {{.*}}"state": "proved"
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    marble.table @w : scalar ["3"] = ["1", "2", "3"]
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / @w{$i}">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"1 / @w{$i mod 3}">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
