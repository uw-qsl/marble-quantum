// A site is witnessed only at a point where its own path condition holds. Here bit 0 is outside the operand only at
// n = 0 (the range of j has width 0), and at that one point the bracket [i == j xor 1] is false, so the site is never
// reached: undecided, a warning, not an error. A search that ignored the path (fault obligation-ignores-path) would call
// it witnessed; without the bracket it is.
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.json' 2> /dev/null
// RUN: FileCheck %s < %t.json
// CHECK: {"guards": [
// CHECK-NEXT: {"guard": "[i == j xor 1]", "within": null}
// CHECK-NEXT: ], "obligations": [
// CHECK: "code": "position", {{.*}}"site": "j >> 0 & 1", "obligation": "0 <= 0 < the width of the range of j", "state": "undecided", "path": 0
// CHECK: "code": "position", {{.*}}"site": "j >> 0 & 1", "obligation": "0 <= 0 < the width of the range of j", "state": "witnessed", "path": null, "witness": {"n": "0", "j": "0"}
!m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
module {
  marble.program "n >= 0" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1] * ($j >> 0 & 1)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"$j >> 0 & 1">) : !m
    marble.return %0 : !m
  }
}
