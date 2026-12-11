// pinned-sum collapse writes a pin it leaves solved for an axis, so a bracket that
// becomes [x - y = 0] is the pin [x = y] (I, a diagonal), and one that solves for no axis is left as it is. Each output
// checked whole, the rule alone. The programs, as marble source, (all with param N >= 1):
// 1. the pin: [t - j + i == i] is no pin of t as written, [i == t] is, and what is left is [i == j]:
//    [| sum t : Range N. [t - j + i == i] * [i == t] * (i + 1) | i, j : Range N |]
// 2. the same with the column pin the primary: the left bracket solves for the rows' axis, [i == j]:
//    [| sum t : Range N. [t - i + j == j] * [t == j] * (j + 1) | i, j : Range N |]
// 3. a constant stays on the right: [i == j + 2]:
//    [| sum t : Range N. [i == t] * [t + 3 == j + 5] * (i + 2) | i, j : Range N |]
// 4. a coefficient of 2 solves for no axis: left as written:
//    [| sum t : Range N. [i == t] * [2 * t == 2 * j] | i, j : Range N |]
// 5. the rest would read the axis (i mod 2): left as written (an even constant: with an odd one the two sides differ
//    in parity and the bracket is 0):
//    [| sum t : Range N. [i == t] * [(t + (i mod 2)) + 2 == j + j] | i, j : Range N |]
// 6. a pin already (a side is an axis): untouched:
//    [| sum t : Range N. [i == t] * [t + 1 == j] * (i + 2) | i, j : Range N |]
// 7. a bracket that is no equality: untouched:
//    [| sum t : Range N. [i == t] * [t + i < 2 * j] | i, j : Range N |]
// 8. over two axes: the axis i.1 solved, [i.1 == j.1]:
//    [| sum t : Range N. [t - j.1 + i.1 == i.1] * [i.1 == t] * [i.2 == j.2] | i, j : Range N * Range N |]
// 9. pins on both sides (each occurrence of t takes the pin of the subformula around it); the polynomial's solution for j
//    would write the mod i as i - 2 * (i div 2), a pin with more nodes than the bracket, so the path is inverted instead,
//    the mod as written: [j == i + 2 * (i mod 2) - (i + 1)]:
//    [| sum t : Range N. [i == t] * [t == j] * [t + 2 * (i mod 2) == i + j + 1] | i, j : Range N |]
// 10. the same with a constant, where the solved pin is no larger: [j = i + 2 - 2 * (i div 2)]:
//    [| sum t : Range N. [i == t] * [t == j] * [t + (i mod 2) + 3 == i + j + 1] * (j + 1) | i, j : Range N |]
//    (9 and 10 hold at i = j = 1 and at i = j = 2: a bracket that no point satisfies under the pin [i == j] is read 0
//    there, and the body is written 0.0.)
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="pinned-sum collapse"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $j + $i == $i] * [$i == $1] * ($i + 1)">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $i + $j == $j] * [$1 == $j] * ($j + 1)">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 + 3 == $j + 5] * ($i + 2)">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [2 * $1 == 2 * $j]">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 + ($i mod 2) + 2 == $j + $j]">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 + 1 == $j] * ($i + 2)">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 + $i < 2 * $j]">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N", "N"], ["N", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $j.1 + $i.1 == $i.1] * [$i.1 == $1] * [$i.2 == $j.2]">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 == $j] * [$1 + 2 * ($i mod 2) == $i + $j + 1]">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 == $j] * [$1 + ($i mod 2) + 3 == $i + $j + 1] * ($j + 1)">) : !m loc("<x>":2:1)
    marble.return %0 : !m loc("<x>":2:1)
  } loc("<x>":1:1)
} loc("<x>":1:1)

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($j + 1)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j + 2] * ($i + 2)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[2 * $i == 2 * $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i + ($i mod 2) + 2 == $j + $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i + 1 == $j] * ($i + 2)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i + $i < 2 * $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N", "N"], ["N", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * [$j == $i + 2 * ($i mod 2) - ($i + 1)]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * [$j == $i + 2 - 2 * ($i div 2)] * ($j + 1)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
