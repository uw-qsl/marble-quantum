// What --marble-pieces, after normalization, no longer remarks on: index-map extraction needs the range of
// each part that is not a bare axis, and the range of `v div N` for v below N is [0, 0] (a floor within one period),
// that of `i xor j` for nonnegative operands is [0, hi_i + hi_j] (a xor b = a + b - 2 (a and b)). A floor that is not
// within a period still has no size for a width, and says so.
// RUN: marble-opt %s -split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true --marble-pieces -verify-diagnostics

!m = !marble.matrix<["N"], ["N"]>

// v div N, v below N: 0, and 0 is a size.
marble.program "N >= 1" {
  %0 = marble.comp "v", "w" (#marble.scalar<"[$v div N < $w]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// v div (N + 1), and (v + 1) div (N + 1): the same.
marble.program "N >= 1" {
  %0 = marble.comp "v", "w" (#marble.scalar<"[($v + 1) div (N + 1) < $w]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// j xor 1: its range is [0, N], the sum of the ends of j and 1, where bits(N) is symbolic.
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// An xor of two variables: [0, 2 N - 2].
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i xor $j == 3] * [$i == 1]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N"], ["N"]>

// i div 2 for i below N: not within a period of 2, a floor with no size for a width.
// expected-remark@+2 {{a comprehension of [$i div 2 < $j] is none of the normal-form pieces: index-map extraction needs the range of $i div 2, whose width is not a size}}
marble.program "N >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i div 2 < $j]">) : !m
  marble.return %0 : !m
}

// -----

!m = !marble.matrix<["N + 1"], ["N"]>

// v below N + 1 divided by N: 1 at v = N, so not within a period.
// expected-remark@+2 {{is none of the normal-form pieces: index-map extraction needs the range of $v div N, whose width is not a size}}
marble.program "N >= 1" {
  %0 = marble.comp "v", "w" (#marble.scalar<"[$v div N < $w]">) : !m
  marble.return %0 : !m
}
