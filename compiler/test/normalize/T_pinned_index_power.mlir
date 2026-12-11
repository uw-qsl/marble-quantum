// A sum's pin can move an Index power's exponent below 0. Under the guard it leaves, a factor is the number power it is
// there; an exponent still at least 0 stays an Index's, and so does a power inside another operation.
// RUN: marble-opt %s --split-input-file --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (sum $1 : Range N. [$1 == $i - 1] * 2 ^ $1)">) : !m
    marble.return %0 : !m
  }
}
// CHECK: [0 <= $i - 1] * 2.0 ^ $i
// CHECK: #f1 = #marble.scalar<"1 / 2">

// -----

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (sum $1 : Range N. [$1 == $i] * 2 ^ $1)">) : !m
    marble.return %0 : !m
  }
}
// CHECK: 2 ^ $i

// -----

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (sum $1 : Range N. [$1 == $i - 1] * ($i div 2 ^ $1))">) : !m
    marble.return %0 : !m
  }
}
// CHECK: $i div 2 ^ ($i - 1)
