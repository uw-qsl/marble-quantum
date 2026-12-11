// The criterion's checks as options of --marble-normalize, in every build: the fork check
// (fork-check, on by default where there are assertions) takes, at every term the strategy reaches, every other rule
// application too and compares the normal forms by ≈; a random seed (random-seed) applies the rules in an order of
// rule and of position drawn from it, and the driver compares its normal form with the strategy's by ≈, refusing a
// difference as error.internal. The program takes ten rules, through a ⊕ and a Σ (trace.mlir's); each run prints the
// strategy's normal form here. AW14's normal forms are ≈ but printed in other orders, so its runs check only that the
// comparisons passed; so do the third's, a program where the seeds reached 2·(P + Q) + 2·(R + S) for
// 2·(P + Q + R + S) until sum narrowing's scale took no sum.
// RUN: marble-opt %s --split-input-file --marble-unfold '--marble-normalize=fork-check=false enforce-termination-order=true' | FileCheck %s
// RUN: marble-opt %s --split-input-file --marble-unfold '--marble-normalize=fork-check=true enforce-termination-order=true' | FileCheck %s
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize="random-seed=1 fork-check=false enforce-termination-order=true" | FileCheck %s
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize="random-seed=2 fork-check=false enforce-termination-order=true" | FileCheck %s
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize="random-seed=3 fork-check=true enforce-termination-order=true" | FileCheck %s
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize="random-seed=18446744073709551615 fork-check=false enforce-termination-order=true" | FileCheck %s

!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["N"], ["N"]>
!m2 = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i <= $j]">) : !m1
      marble.yield %1 : !m1
    } : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m1
    %3 = marble.sum "a" : !marble.shape<["2"]> {
      %4 = marble.comp "i", "j" (#marble.scalar<"$a * [$i == $j]">) : !m2
      %5 = marble.kron %4, %2 : (!m2, !m1) -> !m
      marble.yield %5 : !m
    } : !m
    %6 = marble.add %0, %3 : (!m, !m) -> !m
    marble.return %6 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + $i + 2 + $j + $i * $i">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
!m2 = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i.1, $i.2) == ($j.1, $j.2)]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"($i.1 + $j.3) * [$i.2 == $j.2]">) : !m1
    %2 = marble.sum "a" : !marble.shape<["2"]> {
      %3 = marble.comp "i", "j" (#marble.scalar<"$i + $a">) : !m2
      %4 = marble.kron %3, %0 : (!m2, !m) -> !m1
      %5 = marble.add %4, %1 : (!m1, !m1) -> !m1
      %6 = marble.matmul %5, %1 : (!m1, !m1) -> !m1
      marble.yield %6 : !m1
    } : !m1
    marble.return %2 : !m1
  }
}

// CHECK: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"($x1 + 1) * [$x1 == $y1]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$x1 <= $y1]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "x1", "y1" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m1
// CHECK-NEXT:     %5 = marble.kron %3, %4 : (!m, !m1) -> !m2
// CHECK-NEXT:     %6 = marble.add %2, %5 : (!m2, !m2) -> !m2
// CHECK-NEXT:     marble.return %6 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK: marble.program "N >= 1"
// CHECK: marble.return
// CHECK: // -----
// CHECK: marble.program "N >= 1"
// CHECK: marble.return
