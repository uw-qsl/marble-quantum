// The shared witness search tries the last two values of each variable's extent: the top of a
// range is a literal of the range, with its neighbours. 1 / (i - 2 N - 3) on Range (2 N + 4) is zero at the top, i = 2 N + 3,
// and is witnessed at N = 1, i = 5: past {0..4}, so the last values of the extent are what reach it. Left undecided,
// it would be a warning where policy says error.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: "site": "1 / (i - 2 * N - 3)", {{.*}}"state": "witnessed", "path": null, "witness": {"N": "1", "i": "5"}
!m = !marble.matrix<["2 * N + 4"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - 2 * N - 3)">) : !m
    marble.return %0 : !m
  }
}
