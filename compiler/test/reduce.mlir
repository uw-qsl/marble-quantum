// marble-reduce shrinks an input while tools/reduce_interesting.sh keeps calling it
// interesting: here, while `marble-opt --marble-unfold --marble-verify-normal` fails with "is not a normal form". The
// input has a result that fails that way, and terms nothing reads; the reduced program keeps the failure and none of those
// terms. A failure of the verifier is not reducible: the reducer only keeps candidates that verify.
// RUN: marble-reduce %s -o %t.reduced --reduction-tree="test=%S/../../tools/reduce_interesting.sh test-arg='is not a normal form',marble-opt,--marble-unfold,--marble-verify-normal"
// RUN: FileCheck %s < %t.reduced
// RUN: not marble-opt %t.reduced --marble-unfold --marble-verify-normal 2>&1 | FileCheck %s --check-prefix=STILL
// A test that does not call the input interesting stops the reducer at once, with its message and a failing status.
// RUN: not marble-reduce %s -o %t.none --reduction-tree="test=%S/../../tools/reduce_interesting.sh test-arg='no such message',marble-opt,--marble-unfold,--marble-verify-normal" 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: not marble-reduce %s -o %t.none --reduction-tree="test=%S/../../tools/reduce_interesting.sh test-arg='is not a normal form',marble-opt,--marble-cut" 2>&1 | FileCheck %s --check-prefix=NONE

// CHECK: marble.program "N >= 1" {
// CHECK-NEXT: marble.comp "i", "j" (#{{.*}}) : !m
// CHECK-NEXT: marble.return
// CHECK-NEXT: }
// STILL: is not a normal form: the rule `pinned-sum collapse`
// NONE: uninterested module will not be reduced
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 == $j]">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"2 * [$i == $j]">) : !m
    %3 = marble.add %0, %2 : (!m, !m) -> !m
    marble.return %1 : !m
  }
}
