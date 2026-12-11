// marblec --cost: t+r writes the same bytes as no flag; t@1e-10 adds the model's block to
// the report, names the second headline by its cost and writes it as the .cost.qasm; a name no model's is a usage
// error with the reader's reason, and nothing is compiled.
// RUN: rm -rf %t.a %t.b %t.c %t.d && marblec %s -o %t.a && marblec %s --cost t+r -o %t.b && diff -r %t.a %t.b
// RUN: marblec %s --cost t@1e-10 -o %t.c && FileCheck %s --check-prefix=MODEL --input-file=%t.c/report.json
// RUN: ls %t.c | FileCheck %s --check-prefix=FILES
// RUN: not marblec %s --cost t@2 -o %t.d 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: not marblec %s --cost toffoli -o %t.d 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not ls %t.d/report.json

// MODEL: "costModel": {
// MODEL-NEXT: "name": "t@1e-10",
// MODEL-NEXT: "epsilon": "1/10000000000",
// MODEL-NEXT: "measure": "T + 100·R",
// MODEL-NEXT: "headline": "least α·(T + 100·R)",
// MODEL-NEXT: "rotationT": "100",
// MODEL-NEXT: "rotationCliffords": null
// MODEL: "headline": "least α·(T + 100·R)"
// MODEL: "synthesisT": {
// MODEL: "file": "program.cost.qasm"
// FILES: program.cost.qasm
// FILES: program.qasm
// BAD: marblec: --cost t@2: the cost model `t@2`: ε = 2 is not in (0, 1)
// UNKNOWN: marblec: --cost toffoli: unknown cost model `toffoli`
!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    marble.table @c : scalar ["2"] = ["0.5", "0.1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"@c{$i} * 2 ^ 1 ^ 2 * -1 ^ 2 + ($i - 1 >> 1) * [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
