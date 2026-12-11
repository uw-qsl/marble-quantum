// The guards of a product are built once for the product: 40 brackets times 40 quotients, each quotient a
// site whose path is the 40 brackets. The 40 sites share that one path, so it is made once: 40 guards put into paths
// (path-guards), each node made once however many sites hold it; and its work (path-steps) is the brackets listed (40),
// the path made (each guard asked of the path's set, then given its node: 40 + 40) and indexed once for the proofs (40),
// not 40 sites x 40 brackets. The report lists its 40 guards once, and its guards table reads each shared
// path once: 40 guards and one look per site (guard-table-steps = 40 + 40). Each site stays undecided, so the proofs
// that try every guard of its path read it whole: its assumptions twice (d and -d) and its witness search once,
// 40 sites x 40 guards x 3 = 4800 (path-reads), exactly what those proofs read.
// Work counted, never time.
// REQUIRES: asserts
// RUN: marble-opt %s --marble-obligations='exploratory=true' --mlir-pass-statistics 2>&1 | FileCheck %s
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s --check-prefix=REPORT < %t.json
// CHECK: (S) 80 guard-table-steps
// CHECK: (S) 40 path-guards
// CHECK: (S) 4800 path-reads
// CHECK: (S) 160 path-steps
// REPORT: {"guard": "[not i == 39]", "within": 38}
// REPORT-NEXT: ], "obligations": [
// REPORT-COUNT-40: "site": "1 / (i - j + {{[0-9]+}})", {{.*}}"path": 39
// REPORT-NOT: "path"
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[not $i == 0] * [not $i == 1] * [not $i == 2] * [not $i == 3] * [not $i == 4] * [not $i == 5] * [not $i == 6] * [not $i == 7] * [not $i == 8] * [not $i == 9] * [not $i == 10] * [not $i == 11] * [not $i == 12] * [not $i == 13] * [not $i == 14] * [not $i == 15] * [not $i == 16] * [not $i == 17] * [not $i == 18] * [not $i == 19] * [not $i == 20] * [not $i == 21] * [not $i == 22] * [not $i == 23] * [not $i == 24] * [not $i == 25] * [not $i == 26] * [not $i == 27] * [not $i == 28] * [not $i == 29] * [not $i == 30] * [not $i == 31] * [not $i == 32] * [not $i == 33] * [not $i == 34] * [not $i == 35] * [not $i == 36] * [not $i == 37] * [not $i == 38] * [not $i == 39] * (1 / ($i - $j + 1)) * (1 / ($i - $j + 2)) * (1 / ($i - $j + 3)) * (1 / ($i - $j + 4)) * (1 / ($i - $j + 5)) * (1 / ($i - $j + 6)) * (1 / ($i - $j + 7)) * (1 / ($i - $j + 8)) * (1 / ($i - $j + 9)) * (1 / ($i - $j + 10)) * (1 / ($i - $j + 11)) * (1 / ($i - $j + 12)) * (1 / ($i - $j + 13)) * (1 / ($i - $j + 14)) * (1 / ($i - $j + 15)) * (1 / ($i - $j + 16)) * (1 / ($i - $j + 17)) * (1 / ($i - $j + 18)) * (1 / ($i - $j + 19)) * (1 / ($i - $j + 20)) * (1 / ($i - $j + 21)) * (1 / ($i - $j + 22)) * (1 / ($i - $j + 23)) * (1 / ($i - $j + 24)) * (1 / ($i - $j + 25)) * (1 / ($i - $j + 26)) * (1 / ($i - $j + 27)) * (1 / ($i - $j + 28)) * (1 / ($i - $j + 29)) * (1 / ($i - $j + 30)) * (1 / ($i - $j + 31)) * (1 / ($i - $j + 32)) * (1 / ($i - $j + 33)) * (1 / ($i - $j + 34)) * (1 / ($i - $j + 35)) * (1 / ($i - $j + 36)) * (1 / ($i - $j + 37)) * (1 / ($i - $j + 38)) * (1 / ($i - $j + 39)) * (1 / ($i - $j + 40))">) : !m
    marble.return %0 : !m
  }
}
