// The option inner-sum-product of --marble-normalize and of --marble-verify-normal: on by default,
// off keeps the sum in the result and takes the rule out of the table. The program is, as marble source,
// param N >= 1; [| sum k : Range N. (i + k) * (k + j) | i, j : Range N |]
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s --check-prefix=ON
// RUN: marble-opt %s --marble-unfold '--marble-normalize=inner-sum-product=true enforce-termination-order=true' | FileCheck %s --check-prefix=ON
// RUN: marble-opt %s --marble-unfold '--marble-normalize=inner-sum-product=false enforce-termination-order=true' | FileCheck %s --check-prefix=OFF
// RUN: not marble-opt %s --marble-unfold --marble-verify-normal 2>&1 | FileCheck %s --check-prefix=VERIFY-ON
// RUN: not marble-opt %s --marble-unfold --marble-verify-normal=inner-sum-product=true 2>&1 | FileCheck %s --check-prefix=VERIFY-ON
// RUN: not marble-opt %s --marble-unfold --marble-verify-normal=inner-sum-product=false 2>&1 | FileCheck %s --check-prefix=VERIFY-OFF
// RUN: not marble-opt %s --marble-unfold --marble-normalize=inner-sum-product=maybe 2>&1 | FileCheck %s --check-prefix=BAD
// RUN: not marble-opt %s --marble-unfold --marble-verify-normal=inner-sum-product=2 2>&1 | FileCheck %s --check-prefix=BAD

// ON-NOT: marble.sum
// ON: marble.return
// OFF: marble.sum "k1"
// With the rule on, it is the first that applies; with it off, sum lifting is.
// VERIFY-ON: the rule `inner-sum product` applies to
// VERIFY-OFF: the rule `sum lifting` applies to
// A value that is not a boolean is refused by the option parser.
// BAD: for the --inner-sum-product option: '{{.*}}' is invalid value for boolean argument
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. ($i + $1) * ($1 + $j)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  }
}
