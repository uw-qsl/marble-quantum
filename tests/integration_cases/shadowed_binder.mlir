// A shadowed binder in dialect input: marble-opt's verifier must REJECT it.
!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 0" {
    %4 = marble.sum "a" : !marble.shape<["2"]> {
      %5 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : !m
      %0 = marble.sum "a" : !marble.shape<["3"]> {
        %2 = marble.comp "i", "j" (#marble.scalar<"$i + $j + 10 * $a">) : !m
        %3 = marble.matmul %5, %2 : (!m, !m) -> !m
        marble.yield %3 : !m
      } : !m
      marble.yield %0 : !m
    } : !m
    marble.return %4 : !m
  }
}
