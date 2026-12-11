// Rule applications as MLIR actions, tagged by the rule's name, on AW14's ⟦i·j + i + 2 + j + i·i⟧: the
// action log lists the strategy's applications in order; a debug counter that skips an application leaves the term
// where that rule would have taken it, the strategy going on to the next rule; one that counts lets that many run. The
// fork check is off, since a skipped application leaves a term another order would take further.
// RUN: marble-opt %s --marble-unfold '--marble-normalize=fork-check=false enforce-termination-order=true' --log-actions-to=- | grep "the rule" | FileCheck %s --check-prefix=LOG
// RUN: marble-opt %s --marble-unfold '--marble-normalize=fork-check=false enforce-termination-order=true' '--mlir-debug-counter=entry sum-skip=1' | FileCheck %s --check-prefix=NOSPLIT
// RUN: marble-opt %s --marble-unfold '--marble-normalize=fork-check=false enforce-termination-order=true' '--mlir-debug-counter=scale extraction-skip=1' | FileCheck %s --check-prefix=SKIP
// RUN: marble-opt %s --marble-unfold '--marble-normalize=fork-check=false enforce-termination-order=true' '--mlir-debug-counter=scale extraction-count=1' | FileCheck %s --check-prefix=COUNT

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * $j + $i + 2 + $j + $i * $i">) : !m
    marble.return %0 : !m
  }
}

// LOG: Action the rule `entry sum` at t0
// LOG-NEXT: Action the rule `scale extraction` at t1
// LOG-NEXT: Action the rule `scale extraction` at t4
// LOG-NEXT: Action the rule `scale extraction` at t2
// LOG-NEXT: Action the rule `constant extraction` at t3
// LOG-NOT: the rule

// NOSPLIT: !m = !marble.matrix<["N"], ["N"]>
// NOSPLIT-NEXT: #f = #marble.scalar<"$i * $j + $i + 2 + $j + $i * $i">
// NOSPLIT-NEXT: module {
// NOSPLIT-NEXT:   marble.program "N >= 1" {
// NOSPLIT-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// NOSPLIT-NEXT:     marble.return %0 : !m
// NOSPLIT-NEXT:   }
// NOSPLIT-NEXT: }

// SKIP: !m = !marble.matrix<["N"], ["N"]>
// SKIP-NEXT: #f = #marble.scalar<"$i * $j">
// SKIP-NEXT: #f1 = #marble.scalar<"($i + $i * $i) * [$i == $j]">
// SKIP-NEXT: #f2 = #marble.scalar<"1">
// SKIP-NEXT: #f3 = #marble.scalar<"2">
// SKIP-NEXT: #f4 = #marble.scalar<"$j * [$i == $j]">
// SKIP-NEXT: module {
// SKIP-NEXT:   marble.program "N >= 1" {
// SKIP-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// SKIP-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// SKIP-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// SKIP-NEXT:     %3 = marble.matmul %1, %2 : (!m, !m) -> !m
// SKIP-NEXT:     %4 = marble.scale (#f3) %2 : !m
// SKIP-NEXT:     %5 = marble.comp "i", "j" (#f4) : !m
// SKIP-NEXT:     %6 = marble.matmul %2, %5 : (!m, !m) -> !m
// SKIP-NEXT:     %7 = marble.add %0, %3, %4, %6 : (!m, !m, !m, !m) -> !m
// SKIP-NEXT:     marble.return %7 : !m
// SKIP-NEXT:   }
// SKIP-NEXT: }

// COUNT: !m = !marble.matrix<["N"], ["N"]>
// COUNT-NEXT: #f = #marble.scalar<"$i * [$i == $j]">
// COUNT-NEXT: #f1 = #marble.scalar<"$j">
// COUNT-NEXT: #f2 = #marble.scalar<"$i + $i * $i">
// COUNT-NEXT: #f3 = #marble.scalar<"1">
// COUNT-NEXT: #f4 = #marble.scalar<"2">
// COUNT-NEXT: module {
// COUNT-NEXT:   marble.program "N >= 1" {
// COUNT-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// COUNT-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// COUNT-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// COUNT-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// COUNT-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// COUNT-NEXT:     %5 = marble.scale (#f4) %4 : !m
// COUNT-NEXT:     %6 = marble.add %2, %3, %5, %1 : (!m, !m, !m, !m) -> !m
// COUNT-NEXT:     marble.return %6 : !m
// COUNT-NEXT:   }
// COUNT-NEXT: }
