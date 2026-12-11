// The obligations of the conventions on the adversarial cases, each with its
// expected state, read from the JSON report (--marble-obligations=report=): a path condition proves a guarded site, an
// unguarded one has a witness (parameters and indices quoted), a Value table's entry is data (undecided at check,
// decided at eval with data=true), a lookup's band proves it, a table read past the old box of minimum + 4 has its
// witness (N = 7), and a site whose range is unknown is undecided, never silent.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.check.json' 2> /dev/null
// RUN: FileCheck %s --check-prefix=CHECK < %t.check.json
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.eval.json data=true' 2> /dev/null
// RUN: FileCheck %s --check-prefix=EVAL < %t.eval.json
// The report is the same bytes in two runs.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.again.json' 2> /dev/null
// RUN: diff %t.check.json %t.again.json

// Each guard of a path condition once, with the index of the guard it sits within; an obligation names its innermost.
// CHECK: {"guards": [
// CHECK-NEXT: {"guard": "[i != j]", "within": null},
// CHECK-NEXT: {"guard": "[i - j + 2 >= 0 and i - j + 2 < 5]", "within": null}
// CHECK-NEXT: ], "obligations": [
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "[i != j] / (i - j)", "obligation": "i - j != 0", "state": "proved", "path": 0
// CHECK: "code": "zero", "convention": "log 0 = 0", "site": "log(j - i)", "obligation": "j - i != 0", "state": "proved", "path": 0
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "1 / (i - j)", "obligation": "i - j != 0", "state": "witnessed", "path": null, "witness": {"N": "1", "i": "0", "j": "0"}
// CHECK: "code": "modulus", "convention": "phase(e, 0) = 1", "site": "phase(i * j, N)", "obligation": "N != 0", "state": "proved", "path": null
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "phase(i * j, N) / sqrt(N)", "obligation": "sqrt(N) != 0", "state": "proved", "path": null
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "1 / w[i mod 3]", "obligation": "w[i mod 3] != 0", "state": "undecided", "path": null, "reason": "it depends on a const's value or a scalar table's entries: undecided at check, decided at eval and compile, where they are given (4.5)"
// CHECK: "code": "lookup", "convention": "a lookup outside its table is 0", "site": "w[i mod 3]", "obligation": "each index of w[...] is a value of the table's index type", "state": "proved", "path": null
// CHECK: "code": "modulus", "convention": "e mod 0 = e", "site": "i mod 3", "obligation": "3 != 0", "state": "proved", "path": null
// CHECK: "code": "zero", "convention": "a negative power of 0, 1/0 = 0", "site": "(n - 1) ^ (n - 3)", "obligation": "n - 3 >= 0 or n - 1 != 0", "state": "witnessed", "path": null, "witness": {"n": "1"}
// CHECK: "code": "parity", "convention": "parity of |e|", "site": "parity(i - j)", "obligation": "i - j >= 0", "state": "witnessed", "path": null, "witness": {"N": "2", "i": "0", "j": "1"}
// CHECK: "code": "lookup", "convention": "a lookup outside its table is 0", "site": "st[i - j + 2]", "obligation": "each index of st[...] is a value of the table's index type", "state": "witnessed", "path": null, "witness": {"N": "4", "i": "0", "j": "3"}
// CHECK: "code": "lookup", "convention": "a lookup outside its table is 0", "site": "st[i - j + 2]", "obligation": "each index of st[...] is a value of the table's index type", "state": "proved", "path": 1
// CHECK: "code": "lookup", "convention": "a lookup outside its table is 0", "site": "c6[(i - j) mod N]", "obligation": "each index of c6[...] is a value of the table's index type", "state": "witnessed", "path": null, "witness": {"N": "7", "i": "0", "j": "1"}
// CHECK: "code": "modulus", "convention": "e mod 0 = e", "site": "(i - j) mod N", "obligation": "N != 0", "state": "proved", "path": null
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "1 / (prod _1 : Range N. _1 + 1 - 5)", "obligation": "prod _1 : Range N. _1 + 1 - 5 != 0", "state": "witnessed", "path": null, "witness": {"N": "5"}
// CHECK: "code": "zero", "convention": "s / 0 = 0", "site": "1 / (prod _1 : Range N. _1 + 1)", "obligation": "prod _1 : Range N. _1 + 1 != 0", "state": "undecided", "path": null, "reason": "no point of the search reaches it, and range analysis and the decider do not prove it"
// EVAL: {"guard": "[i != j]", "within": null},
// EVAL-NEXT: {"guard": "[i - j + 2 >= 0 and i - j + 2 < 5]", "within": null}
// EVAL: "code": "zero", "convention": "s / 0 = 0", "site": "1 / w[i mod 3]", "obligation": "w[i mod 3] != 0", "state": "witnessed", "path": null, "witness": {"N": "3", "i": "2"}
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1, n >= 1" {
    marble.table @w : scalar ["3"] = ["1", "2", "0"]
    marble.table @st : index ["5"] = ["0", "1", "2", "3", "4"]
    marble.table @c6 : index ["6"] = ["0", "1", "2", "3", "4", "5"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i != $j] / ($i - $j)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"if $i != $j then log($j - $i) else 0">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - $j)">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"phase($i * $j, N) / sqrt(N)">) : !m
    %4 = marble.comp "i", "j" (#marble.scalar<"1 / @w{$i mod 3}">) : !m
    %5 = marble.comp "i", "j" (#marble.scalar<"(1.0 * (n - 1)) ^ (n - 3)">) : !m
    %6 = marble.comp "i", "j" (#marble.scalar<"parity($i - $j)">) : !m
    %7 = marble.comp "i", "j" (#marble.scalar<"@st[$i - $j + 2]">) : !m
    %8 = marble.comp "i", "j" (#marble.scalar<"[$i - $j + 2 >= 0 and $i - $j + 2 < 5] * @st[$i - $j + 2]">) : !m
    %9 = marble.comp "i", "j" (#marble.scalar<"@c6[($i - $j) mod N]">) : !m
    %10 = marble.comp "i", "j" (#marble.scalar<"1 / (prod $k : Range N. ($k + 1) - 5)">) : !m
    %11 = marble.comp "i", "j" (#marble.scalar<"1 / (prod $k : Range N. ($k + 1))">) : !m
    %12 = marble.add %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11 : (!m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m) -> !m
    marble.return %12 : !m
  }
}
