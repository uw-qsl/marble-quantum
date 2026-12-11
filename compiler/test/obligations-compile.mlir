// Compile's policy: a site witnessed only with the values given (a const's, a scalar table's entries) is
// a warning, marked "by_data" in the report; one witnessed without them stays an error, as at check (here 1 / (i - j),
// and the lookup past w's end, a warning at check already). Under strict the first kind is an error too.
// RUN: marble-opt %s --marble-obligations='compile=true data=true consts=c=1 report=%t.json' -verify-diagnostics
// RUN: FileCheck %s < %t.json
// RUN: not marble-opt %s --marble-obligations='compile=true strict=true data=true consts=c=1' 2>&1 | FileCheck %s --check-prefix=STRICT
// CHECK: "site": "1 / w[i]", {{.*}}"state": "witnessed", "path": null, "witness": {"n": "4", "i": "3"}, "by_data": true
// CHECK-NOT: by_data
// CHECK: "site": "[i == j] / (c - 1)", {{.*}}"state": "witnessed", {{.*}}"by_data": true
// CHECK-NOT: by_data
// STRICT: error: zero: `1 / w[i]` reaches the convention
// STRICT: error: zero: `[i == j] / (c - 1)` reaches the convention
// STRICT: error: zero: `1 / (i - j)` reaches the convention
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    marble.const @c
    marble.table @w : scalar ["3"] = ["1", "2", "3"]
    // expected-warning@+2 {{zero: `1 / w[i]` reaches the convention "s / 0 = 0" at n = 4, i = 3; the obligation is w[i] != 0 (with the values given: the program is checked, and the data reach the convention)}}
    // expected-warning@+1 {{lookup: `w[i]` reaches the convention "a lookup outside its table is 0"}}
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / @w{$i}">) : !m
    // expected-warning@+1 {{(with the values given: the program is checked, and the data reach the convention)}}
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] / (@c - 1)">) : !m
    // expected-error@+1 {{zero: `1 / (i - j)` reaches the convention "s / 0 = 0" at n = 1, i = 0, j = 0; the obligation is i - j != 0}}
    %2 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - $j)">) : !m
    %3 = marble.add %0, %1, %2 : (!m, !m, !m) -> !m
    marble.return %3 : !m
  }
}
