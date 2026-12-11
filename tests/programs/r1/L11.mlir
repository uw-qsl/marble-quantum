!m = !marble.matrix<["3", "2^n"], ["3", "2^n"]>
!m1 = !marble.matrix<["2^n"], ["2^n"]>
module {
  marble.program "n >= 0" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"] loc("tests/programs/corpus/L11.mb":3:1)
    %0 = marble.dsum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j + @vel[$a]) mod 2 ^ n]">) : !m1 loc("tests/programs/corpus/L11.mb":4:19)
      marble.yield %1 : !m1 loc("tests/programs/corpus/L11.mb":4:19)
    } : !m loc("tests/programs/corpus/L11.mb":4:1)
    marble.return %0 : !m loc("tests/programs/corpus/L11.mb":4:1)
  } loc("tests/programs/corpus/L11.mb":1:1)
} loc("tests/programs/corpus/L11.mb":1:1)
