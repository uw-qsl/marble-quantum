!m = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.sum "p" : !marble.shape<["n"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> $p & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L29.mb":4:19))
      marble.yield %1 : !m loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L29.mb":4:19))
    } : !m loc("tests/programs/corpus/L29.mb":4:2)
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << 0]">) : !m loc(callsite("frontend/lib/pauli.mb":5:17 at "tests/programs/corpus/L29.mb":4:32))
    %3 = marble.scale (#marble.scalar<"im">) %2 : !m loc("tests/programs/corpus/L29.mb":4:27)
    %4 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> 0 & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L29.mb":4:39))
    %5 = marble.matmul %3, %4 : (!m, !m) -> !m loc("tests/programs/corpus/L29.mb":4:27)
    %6 = marble.add %0, %5 : (!m, !m) -> !m loc("tests/programs/corpus/L29.mb":4:2)
    marble.return %6 : !m loc("tests/programs/corpus/L29.mb":4:2)
  } loc("tests/programs/corpus/L29.mb":1:1)
} loc("tests/programs/corpus/L29.mb":1:1)
