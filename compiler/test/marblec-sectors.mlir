// The gate through marblec: F1 on (Range 3)³ compresses to its velocity reversals' sectors, four 2 × 2 dense cores, at
// α = σ₁ = √(17251 + 81√44457)/32 = 5.790087 (the fused sum, 7.200271, stays on the frontier; the baseline, 355/4,
// dominated by the fused sum and by the compression too, leaves it);
// the report and the QASM are the same bytes twice.
// RUN: rm -rf %t.d %t.e && marblec %s -o %t.d
// RUN: FileCheck %s --input-file=%t.d/report.json
// RUN: marblec %s -o %t.e && diff -r %t.d %t.e
// RUN: head -1 %t.d/program.qasm | FileCheck %s --check-prefix=HEAD
// HEAD: OPENQASM 3.0;
// CHECK: "frontier": [
// CHECK: "realization": "compression⟨split 2+2+2+2, c = -1, σ₁⟩"
// CHECK: "expression": "1/32 * sqrt(17251 + 81 * sqrt(44457))"
// CHECK: "5.790087099"
// CHECK: "efficient": true
// CHECK: "7.200270911"
// CHECK-NOT: "88.75000000"
!m = !marble.matrix<["3", "3", "3"], ["3", "3", "3"]>
module {
  marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<"@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * @vel[$b.2] + @vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]">) : !m
    marble.return %0 : !m
  }
}
