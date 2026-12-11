// A search not run says so: eight parameters and two indices make a box past the cap of 2^20
// points times terms, nothing is tried, and the site is undecided with that as its reason, not
// "no point of the search reaches it" (which, with four parameters, the same site is witnessed instead).
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / (c + d + e + f + g + h - i - j - 2)", {{.*}}"state": "undecided", "path": null, "reason": "the witness search was not run: its box, points times terms, is past the cap of 2^20, and range analysis and the decider do not prove it"
!m = !marble.matrix<["a"], ["b"]>
module {
  marble.program "a >= 1, b >= 1, c >= 1, d >= 1, e >= 1, f >= 1, g >= 1, h >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / (c + d + e + f + g + h - $i - $j - 2)">) : !m
    marble.return %0 : !m
  }
}
