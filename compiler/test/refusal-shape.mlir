// A refusal has one shape from marble_math to marble-opt: its message keeps its wording and
// ends with the kind, the resource's name, the amount used and the amount allowed. The compiler's refusals outside
// normalization: the unshare budget of expanded trees here (2^18 copies past 100000), and the unfold budget in
// unfold-budget.mlir.
// RUN: marble-opt %s --marble-test-unshare -verify-diagnostics

!m = !marble.matrix<["N"], ["N"]>
// expected-error-re@+1 {{its tree is over the budget of expanded trees, 100000. Use --budget unfolded_program_size={{[0-9]+}}. [out of a resource: unfolded_program_size: used }}
marble.program "N >= 4" {
  %0 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !m
  %1 = marble.add %0, %0 : (!m, !m) -> !m
  %2 = marble.add %1, %1 : (!m, !m) -> !m
  %3 = marble.add %2, %2 : (!m, !m) -> !m
  %4 = marble.add %3, %3 : (!m, !m) -> !m
  %5 = marble.add %4, %4 : (!m, !m) -> !m
  %6 = marble.add %5, %5 : (!m, !m) -> !m
  %7 = marble.add %6, %6 : (!m, !m) -> !m
  %8 = marble.add %7, %7 : (!m, !m) -> !m
  %9 = marble.add %8, %8 : (!m, !m) -> !m
  %10 = marble.add %9, %9 : (!m, !m) -> !m
  %11 = marble.add %10, %10 : (!m, !m) -> !m
  %12 = marble.add %11, %11 : (!m, !m) -> !m
  %13 = marble.add %12, %12 : (!m, !m) -> !m
  %14 = marble.add %13, %13 : (!m, !m) -> !m
  %15 = marble.add %14, %14 : (!m, !m) -> !m
  %16 = marble.add %15, %15 : (!m, !m) -> !m
  %17 = marble.add %16, %16 : (!m, !m) -> !m
  %18 = marble.add %17, %17 : (!m, !m) -> !m
  marble.return %18 : !m
}
