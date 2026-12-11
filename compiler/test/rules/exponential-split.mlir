// The rule `exponential split` alone, with no strategy: where it fires (an exponent of a row part and a column part), and where
// it does not (the exponent is not a sum), each output checked whole; a phase splits as an exp does, phase(a + b, m) =
// phase(a, m) * phase(b, m), and a negated sum's summands are its summands negated. The programs, as marble source:
// param N >= 1
// [| exp(im * i / N + im * j / N) | i, j : Range N |]
// [| exp(im * i * j / N) | i, j : Range N |]
// [| phase(i + N - j, N) | i, j : Range N |]
// [| exp(-(i + 2 * j)) | i, j : Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-apply-rule='rule="exponential split"' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(im * $i / N + im * $j / N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(im * $i * $j / N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase($i + N - $j, N)">) : !m
    marble.return %0 : !m
  }
}
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(-($i + 2 * $j))">) : !m
    marble.return %0 : !m
  }
}

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"exp(im * $i / N) * exp(im * $j / N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"exp(im * $i * $j / N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"phase($i, N) * phase(N, N) * phase(-1 * $j, N)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"exp(-1 * $i) * exp(-2 * $j)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
