// The dev check's termination order on 2·((P + 3I) @ (P + 5I)), P = H + 2·((H + 3I) @ (H + 5I)) over a Hubbard H:
// the values of the nested products of sums share long runs of terms, and their comparison
// reads past the allowance of the dev checks (10^5 steps). Inconclusive there, as a check out of its own steps:
// the dev and asan builds normalize the program as the release build does, with no internal error.
// RUN: marble-opt %s --marble-unfold --marble-normalize=enforce-termination-order=true | FileCheck %s
// CHECK: marble.program
// CHECK: marble.return
!m = !marble.matrix<["2^(2 * L * L)"], ["2^(2 * L * L)"]>
#loc0 = loc(callsite("hubbard_products.mb":12:1 at "hubbard_products.mb":14:7))
#loc1 = loc(callsite("hubbard_products.mb":8:73 at #loc0))
#loc2 = loc(callsite("frontend/lib/pauli.mb":8:17 at #loc1))
#loc3 = loc(callsite("frontend/lib/pauli.mb":8:29 at #loc1))
#loc4 = loc(callsite("hubbard_products.mb":8:97 at #loc0))
#loc5 = loc(callsite("frontend/lib/pauli.mb":9:17 at #loc4))
#loc6 = loc(callsite("frontend/lib/pauli.mb":9:29 at #loc4))
#loc7 = loc(callsite("hubbard_products.mb":8:185 at #loc0))
#loc8 = loc(callsite("hubbard_products.mb":8:204 at #loc0))
#loc9 = loc(callsite("hubbard_products.mb":12:19 at "hubbard_products.mb":14:7))
module {
  marble.program "L >= 1" {
    marble.const @t loc("hubbard_products.mb":2:1)
    marble.const @u loc("hubbard_products.mb":2:1)
    marble.table @dx : index ["4"] = ["1", "-1", "0", "0"] loc("hubbard_products.mb":4:1)
    marble.table @dy : index ["4"] = ["0", "0", "1", "-1"] loc("hubbard_products.mb":5:1)
    %0 = marble.sum "s" : !marble.shape<["2"]> {
      %1 = marble.sum "x" : !marble.shape<["L"]> {
        %2 = marble.sum "y" : !marble.shape<["L"]> {
          %3 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ parity($j & (1 << $s * L * L + $x * L + $y) - 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":7:17 at #loc2))
          %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1 << $s * L * L + $x * L + $y]">) : !m loc(callsite("frontend/lib/pauli.mb":5:17 at #loc3))
          %5 = marble.matmul %3, %4 : (!m, !m) -> !m loc(callsite("frontend/lib/pauli.mb":8:17 at #loc1))
          %6 = marble.scale (#marble.scalar<"-@t / 2 * im">) %5 : !m loc(callsite("hubbard_products.mb":8:58 at #loc0))
          %7 = marble.sum "d" : !marble.shape<["4"]> {
            %8 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ parity($j & (1 << $s * L * L + (($x + @dx[$d]) mod L * L) + (($y + @dy[$d]) mod L)) - 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":7:17 at #loc5))
            %9 = marble.comp "i", "j" (#marble.scalar<"im * (-1) ^ ($j >> $s * L * L + (($x + @dx[$d]) mod L * L) + (($y + @dy[$d]) mod L) & 1) * [$i == $j xor 1 << $s * L * L + (($x + @dx[$d]) mod L * L) + (($y + @dy[$d]) mod L)]">) : !m loc(callsite("frontend/lib/pauli.mb":6:17 at #loc6))
            %10 = marble.matmul %6, %8, %9 : (!m, !m, !m) -> !m loc(callsite("hubbard_products.mb":8:58 at #loc0))
            marble.yield %10 : !m loc(callsite("hubbard_products.mb":8:58 at #loc0))
          } : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
          marble.yield %7 : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
        } : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
        marble.yield %2 : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
      } : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
      marble.yield %1 : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
    } : !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
    %11 = marble.sum "x" : !marble.shape<["L"]> {
      %12 = marble.sum "y" : !marble.shape<["L"]> {
        %13 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> 0 * L * L + $x * L + $y & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at #loc7))
        %14 = marble.scale (#marble.scalar<"@u / 4">) %13 : !m loc(callsite("hubbard_products.mb":8:176 at #loc0))
        %15 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($j >> 1 * L * L + $x * L + $y & 1) * [$i == $j]">) : !m loc(callsite("frontend/lib/pauli.mb":4:17 at #loc8))
        %16 = marble.matmul %14, %15 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":8:176 at #loc0))
        marble.yield %16 : !m loc(callsite("hubbard_products.mb":8:176 at #loc0))
      } : !m loc(callsite("hubbard_products.mb":8:155 at #loc0))
      marble.yield %12 : !m loc(callsite("hubbard_products.mb":8:155 at #loc0))
    } : !m loc(callsite("hubbard_products.mb":8:155 at #loc0))
    %17 = marble.add %0, %11 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":8:11 at #loc0))
    %18 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m loc(callsite("hubbard_products.mb":9:9 at #loc9))
    %19 = marble.scale (#marble.scalar<"3">) %18 : !m loc(callsite("hubbard_products.mb":12:15 at "hubbard_products.mb":14:7))
    %20 = marble.add %17, %19 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":12:11 at "hubbard_products.mb":14:7))
    %21 = marble.scale (#marble.scalar<"5">) %18 : !m loc(callsite("hubbard_products.mb":12:29 at "hubbard_products.mb":14:7))
    %22 = marble.add %17, %21 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":12:25 at "hubbard_products.mb":14:7))
    %23 = marble.matmul %20, %22 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":12:11 at "hubbard_products.mb":14:7))
    %24 = marble.scale (#marble.scalar<"2">) %23 : !m loc(callsite("hubbard_products.mb":12:5 at "hubbard_products.mb":14:7))
    %25 = marble.add %17, %24 : (!m, !m) -> !m loc(callsite("hubbard_products.mb":12:1 at "hubbard_products.mb":14:7))
    %26 = marble.add %25, %19 : (!m, !m) -> !m loc("hubbard_products.mb":14:7)
    %27 = marble.add %25, %21 : (!m, !m) -> !m loc("hubbard_products.mb":14:40)
    %28 = marble.matmul %26, %27 : (!m, !m) -> !m loc("hubbard_products.mb":14:7)
    %29 = marble.scale (#marble.scalar<"2">) %28 : !m loc("hubbard_products.mb":14:1)
    marble.return %29 : !m loc("hubbard_products.mb":14:1)
  } loc("hubbard_products.mb":1:1)
} loc("hubbard_products.mb":1:1)
