!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "2^n"], ["2", "2^n"]>
!m2 = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 1" {
    marble.const @A loc("tests/programs/corpus/L35.mb":3:1)
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << 0]">) : !m loc(callsite("frontend/lib/pauli.mb":5:17 at "tests/programs/corpus/L35.mb":6:23))
    %1 = marble.comp "i", "j" (#marble.scalar<"im * (-1) ^ ($j >> 0 & 1) * [$i == $j xor 1 << 0]">) : !m loc(callsite("frontend/lib/pauli.mb":6:17 at "tests/programs/corpus/L35.mb":6:44))
    %2 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> 0 & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L35.mb":6:65))
    %3 = marble.sum "k" : !marble.shape<["n"]> {
      %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << $k]">) : !m2 loc(callsite("frontend/lib/pauli.mb":5:17 at "tests/programs/corpus/L35.mb":6:35))
      %5 = marble.kron %0, %4 : (!m, !m2) -> !m1 loc("tests/programs/corpus/L35.mb":6:23)
      %6 = marble.comp "i", "j" (#marble.scalar<"im * (-1) ^ ($j >> $k & 1) * [$i == $j xor 1 << $k]">) : !m2 loc(callsite("frontend/lib/pauli.mb":6:17 at "tests/programs/corpus/L35.mb":6:56))
      %7 = marble.kron %1, %6 : (!m, !m2) -> !m1 loc("tests/programs/corpus/L35.mb":6:44)
      %8 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> $k & 1) * [$i == $j]">) : !m2 loc(callsite("frontend/lib/pauli.mb":4:17 at "tests/programs/corpus/L35.mb":6:77))
      %9 = marble.kron %2, %8 : (!m, !m2) -> !m1 loc("tests/programs/corpus/L35.mb":6:65)
      %10 = marble.add %5, %7, %9 : (!m1, !m1, !m1) -> !m1 loc("tests/programs/corpus/L35.mb":6:23)
      %11 = marble.scale (#marble.scalar<"@A">) %10 : !m1 loc("tests/programs/corpus/L35.mb":6:18)
      marble.yield %11 : !m1 loc("tests/programs/corpus/L35.mb":6:18)
    } : !m1 loc("tests/programs/corpus/L35.mb":6:1)
    marble.return %3 : !m1 loc("tests/programs/corpus/L35.mb":6:1)
  } loc("tests/programs/corpus/L35.mb":1:1)
} loc("tests/programs/corpus/L35.mb":1:1)
