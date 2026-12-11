!m = !marble.matrix<["2^n"], ["2^n"]>
#loc0 = loc(callsite("tests/programs/corpus/hop.mb":4:13 at "tests/programs/corpus/L36.mb":7:25))
#loc1 = loc(callsite("tests/programs/corpus/hop.mb":4:20 at "tests/programs/corpus/L36.mb":7:25))
#loc2 = loc(callsite("tests/programs/corpus/hop.mb":4:31 at "tests/programs/corpus/L36.mb":7:25))
#loc3 = loc(callsite("tests/programs/corpus/hop.mb":4:38 at "tests/programs/corpus/L36.mb":7:25))
module {
  marble.program "n >= 2" {
    marble.const @h loc("tests/programs/corpus/L36.mb":4:1)
    %0 = marble.sum "p" : !marble.shape<["n - 1"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << $p]">) : !m loc(callsite("frontend/lib/pauli.mb":5:17 at #loc0))
      %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << $p + 1]">) : !m loc(callsite("frontend/lib/pauli.mb":5:17 at #loc1))
      %3 = marble.matmul %1, %2 : (!m, !m) -> !m loc(callsite("tests/programs/corpus/hop.mb":4:13 at "tests/programs/corpus/L36.mb":7:25))
      %4 = marble.comp "i", "j" (#marble.scalar<"im * (-1) ^ ($j >> $p & 1) * [$i == $j xor 1 << $p]">) : !m loc(callsite("frontend/lib/pauli.mb":6:17 at #loc2))
      %5 = marble.comp "i", "j" (#marble.scalar<"im * (-1) ^ ($j >> $p + 1 & 1) * [$i == $j xor 1 << $p + 1]">) : !m loc(callsite("frontend/lib/pauli.mb":6:17 at #loc3))
      %6 = marble.matmul %4, %5 : (!m, !m) -> !m loc(callsite("tests/programs/corpus/hop.mb":4:31 at "tests/programs/corpus/L36.mb":7:25))
      %7 = marble.add %3, %6 : (!m, !m) -> !m loc(callsite("tests/programs/corpus/hop.mb":4:13 at "tests/programs/corpus/L36.mb":7:25))
      marble.yield %7 : !m loc(callsite("tests/programs/corpus/hop.mb":4:13 at "tests/programs/corpus/L36.mb":7:25))
    } : !m loc("tests/programs/corpus/L36.mb":7:2)
    %8 = marble.sum "p" : !marble.shape<["n"]> {
      %9 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> $p & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L36.mb":7:56))
      %10 = marble.scale (#marble.scalar<"@h">) %9 : !m loc("tests/programs/corpus/L36.mb":7:52)
      marble.yield %10 : !m loc("tests/programs/corpus/L36.mb":7:52)
    } : !m loc("tests/programs/corpus/L36.mb":7:35)
    %11 = marble.add %0, %8 : (!m, !m) -> !m loc("tests/programs/corpus/L36.mb":7:2)
    marble.return %11 : !m loc("tests/programs/corpus/L36.mb":7:2)
  } loc("tests/programs/corpus/L36.mb":1:1)
} loc("tests/programs/corpus/L36.mb":1:1)
