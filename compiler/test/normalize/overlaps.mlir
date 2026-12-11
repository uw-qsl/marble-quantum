// The forks and order failures the program generators found, and their
// neighbours, each normal form checked whole, the fork check on in every build and the termination order enforced. Written by write_overlaps.py beside it. The programs, as marble source:
// 1. a body names a Σ index it does not read: written as it reads, 1, so sum narrowing takes the Σ (not sum sinking, whose order rose):
//    sum a : Range 2. [| (-1)^a * (-1)^a | i, j : Range N |]
// 2. the same, a − a:
//    sum a : Range 2. [| (a - a) * a | i : Range (N + 1), j : Range N |]
// 3. the same under a ⊕, beside what it reads:
//    dsum a : Range 2. [| (a - a + 1) * [i <= j] | i, j : Range N |]
// 4. the index read by a closed factor of the column side alone: sum sinking, not the inner-sum product:
//    sum a : Range 2. [| [a <= i] * -(a * j) | i, j : Range N |]
// 5. the index read by a column factor too: the inner-sum product:
//    sum a : Range 2. [| [a <= i] * [a <= j] | i, j : Range N |]
// 6. a scale whose factor reads as one, -1·(-1)^1, made by floating: its operand:
//    [| -((-1)^(1 - i)) | i, j : Range N |]
// 7. closed factors that read as one: no scale:
//    [| (-1) * (-1) * [i <= j] | i, j : Range N |]
// 8. a comprehension under the Σ sum lifting makes, forked at the Σ:
//    [| (sum k : Range N. [k < i] * (-1)^(N - j)) | i, j : Range N |]
// 9. distribution waits for pinned-sum collapse in a factor:
//    [| (i - 2 + N * j) * (sum k : Range N. [k == j] * i) | i, j : Range N |]
// 10. distribution waits for sum lifting in a factor:
//    [| (sum k : Range N. [k < j] * -(j - i)) * (2 + i + j) | i, j : Range N |]
// 11. the Kronecker split waits for the exponential split:
//    [| (-1)^(i.1 - j.1) | i, j : Range 2 * Range N |]
// 12. scale extraction waits for the exponential split:
//    [| (-1)^(i.1 - j.1) * (i.1 + 2) | i, j : Range 2 * Range N |]
// 13. the exponential split of a one-sided power: its parts are no index map's (the order):
//    [| (-1)^(i.2 + i.1.1) * [i.1.2 == j.1.2] | i, j : (Range 2 * Range 2) * Range N |]
// 14. a bracket that reads as one in a product: no factor 1 is left:
//    [| i * [i < N] + j | i, j : Range N |]
// 15. a body that reads as 0 once a pinned sum collapses: written so after the collapse, not left for sum sinking:
//    sum a : Range 2. [| sum t : Range N. [i <= a + 2] * (a + 4) * [t - j + N == (((i + j) mod N) + a * a) mod N] * [i == t] * [t == j] | i, j : Range N |]
// 16. a body that reads as a diagonal once a pinned sum collapses:
//    [| sum t : Range N. [t - j + i == i] * [i == t] * (i + 1) | i, j : Range N |]
// 17. sum narrowing takes no sum: Σa. (U + L) is 2·U + 2·L, no scale over a sum:
//    sum a : Range 2. ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |])
// 18. index-map extraction waits for the exponential split:
//    [| phase((i * i + 1) * j, N) * exp(i + j) | i, j : Range N |]
// 19. the same with four factors:
//    [| phase((i * i + 1) * j, N) * exp(i + j) * exp(2 * i + j) * (-1)^(i + j + 1) | i, j : Range N |]
// 20. a part in a bracket beside a sign that splits:
//    [| [i * i + 1 <= j] * (-1)^(i + j) | i, j : Range N |]
// 21. a part that names an axis it does not read: no zero is left:
//    [| [i + (j - j) * 2 <= j] | i, j : Range N |]
// 22. sum narrowing takes no scale of a sum either: Σa. 2·(U + L) floats the 2, 2·(3·U + 3·L):
//    sum a : Range 3. (2 * ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |]))
// 23. the same through two scales:
//    sum a : Range 3. (2 * (3 * ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |])))
// 24. the same under a ⊕, which narrowing takes whole:
//    dsum a : Range 2. (2 * ([| [i <= j] | i, j : Range N |] + [| [i < j] | i, j : Range N |]))
// 25. interchange at a chain's first aligned pair: two pairs need not rejoin:
//    def I2 = [| [i == j] | i, j : Range 2 |]
//    def IN = [| [i == j] | i, j : Range N |]
//    def J2N = [| 1 | i, j : Range 2 * Range N |]
//    def JN = [| 1 | i, j : Range N |]
//    def NOT = [| [not i == j] | i, j : Range 2 * Range 2 |]
//    def D = [| [i == j] * (i + 1) | i, j : Range 2 |]
//    def E = [| (j + 1) * [i == j] | i, j : Range N |]
//    (I2 kron J2N) @ (D kron I2 kron IN) @ (NOT kron (JN @ E))
// 26. the same where only the second pair aligns:
//    def I2 = [| [i == j] | i, j : Range 2 |]
//    def IN = [| [i == j] | i, j : Range N |]
//    def JN = [| 1 | i, j : Range N |]
//    def J2N = [| 1 | i, j : Range 2 * Range N |]
//    def D = [| [i == j] * (i + 1) | i, j : Range 2 |]
//    def E = [| (j + 1) * [i == j] | i, j : Range N |]
//    J2N @ (D kron IN) @ (I2 kron (JN @ E))
// 27. scale extraction waits for no Σ that cannot come down to it: the other operand reads a:
//    sum a : Range 2. ([| [a == i] | i, j : Range 2 |] @ [| (a + 1) * [i == j] | i, j : Range 2 |])
// 28. the same where it can: narrowing brings the Σ to the pin, which collapses:
//    sum a : Range 2. ([| [a == i] | i, j : Range 2 |] @ [| (j + 1) * [i == j] | i, j : Range 2 |])
// 29. the exponential split splits a closed group off a mixed power (the splits component):
//    [| (j - 1)^(i + 1) | i, j : Range N |]
// 30. the split factor inside another factor too: split there as well:
//    [| 2^(i + j) * [2^(i + j) < N] | i, j : Range N |]
// 31. found once the order passed it: interchange is its chain's last matrix rule, so it waits for matrix distribution; distributed, each summand's chain has its own first pair:
//    dsum a : Range 2. ((([| [i == j] * (i.1 + 1) * (a + 1) | i, j : Range 2 * Range 2 |] kron [| [i <= j] * (a + 1) | i, j : Range N |]) @ ([| [i == j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] | i, j : Range 2 * Range N |]) @ ([| [not i == j] | i, j : Range 2 |] kron [| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [i == j] * (i + 1) * (a + 1) | i, j : Range N |])) @ (([| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [not i == j] * (a + 1) | i, j : Range 2 * Range N |]) + (2 * ([| [i == j] | i, j : Range 2 |] kron [| (j + 1) * [i == j] * (a + 1) | i, j : Range 2 |] kron [| (j + 1) * [i == j] | i, j : Range N |]))) @ (([| [i.1 == j.1] * [i.2 <= j.2] | i, j : Range 2 * Range 2 |] kron [| [i == j] * (i + 1) * (a + 1) | i, j : Range N |]) @ ([| [not i == j] | i, j : Range 2 * Range 2 |] kron [| [i <= j] | i, j : Range N |]) @ (2 * ([| (j + 1) * [i == j] * (a + 1) | i, j : Range 2 |] kron [| 1 | i, j : Range 2 * Range N |]))))
// 32. interchange waits while scale floating applies at its chain; floated, the scaled operands are krons that align first:
//    sum a : Range 2. (((2 * ([| [i == j] * (i + 1) | i, j : Range 2 |] kron [| [not i == j] | i, j : Range 2 * Range N |])) @ (2 * ([| (j + 1) * [i == j] | i, j : Range 2 |] kron [| [i <= j] | i, j : Range 2 |] kron [| [i <= j] | i, j : Range N |]))) @ (([| [not i == j] | i, j : Range 2 |] kron [| [i.1 == j.1] * [i.2 <= j.2] | i, j : Range 2 * Range N |]) + ([| [i <= j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range N |])) @ ([| 1 | i, j : Range 2 * Range 2 |] kron [| [i == j] * (a + 1) | i, j : Range N |]))
// 33. the sign cancels beside a factor the product's form would expand: the scale is (N + 1)^3:
//    [| (-1)^(N - i) * (-1)^(N + j) * (N + 1)^3 * [i <= j] | i, j : Range N |]
// 34. the pin the collapse leaves is solved for the rows' axis, the column pin the primary: [i = j]:
//    [| sum t : Range N. [t - i + j == j] * [t == j] * (j + 1) | i, j : Range N |]
// 35. a constant stays on the right, [i = j + 2], a map and no diagonal:
//    [| sum t : Range N. [i == t] * [t + 3 == j + 5] * (i + 2) | i, j : Range N |]
// 36. over two axes: [i.1 = j.1] solved beside the pin of the second:
//    [| sum t : Range N. [t - j.1 + i.1 == i.1] * [i.1 == t] * [i.2 == j.2] | i, j : Range N * Range N |]
// RUN: marble-opt %s --split-input-file --marble-unfold '--marble-normalize=fork-check=true enforce-termination-order=true' | FileCheck %s

!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ $a * (-1) ^ $a">) : !m loc("<overlaps>":2:18)
      marble.yield %1 : !m loc("<overlaps>":2:18)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N + 1"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a - $a) * $a">) : !m loc("<overlaps>":2:18)
      marble.yield %1 : !m loc("<overlaps>":2:18)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a - $a + 1) * [$i <= $j]">) : !m1 loc("<overlaps>":2:19)
      marble.yield %1 : !m1 loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$a <= $i] * -($a * $j)">) : !m loc("<overlaps>":2:18)
      marble.yield %1 : !m loc("<overlaps>":2:18)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$a <= $i] * [$a <= $j]">) : !m loc("<overlaps>":2:18)
      marble.yield %1 : !m loc("<overlaps>":2:18)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"-(-1) ^ (1 - $i)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"-1 * -1 * [$i <= $j]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 < $i] * (-1) ^ (N - $j)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i - 2 + N * $j) * (sum $1 : Range N. [$1 == $j] * $i)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(sum $1 : Range N. [$1 < $j] * -($j - $i)) * (2 + $i + $j)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($i.1 - $j.1)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($i.1 - $j.1) * ($i.1 + 2)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($i.3 + $i.1) * [$i.2 == $j.2]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i * [$i < N] + $j">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i <= $a + 2] * ($a + 4) * [$1 - $j + N == ((($i + $j) mod N) + $a * $a) mod N] * [$i == $1] * [$1 == $j]">) : !m loc("<overlaps>":2:18)
      marble.yield %1 : !m loc("<overlaps>":2:18)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $j + $i == $i] * [$i == $1] * ($i + 1)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m loc("<overlaps>":2:19)
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m loc("<overlaps>":2:53)
    %2 = marble.add %0, %1 : (!m, !m) -> !m loc("<overlaps>":2:19)
    %3 = marble.sum "a" : !marble.shape<["2"]> {
      marble.yield %2 : !m loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %3 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(($i * $i + 1) * $j, N) * exp($i + $j)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"phase(($i * $i + 1) * $j, N) * exp($i + $j) * exp(2 * $i + $j) * (-1) ^ ($i + $j + 1)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i * $i + 1 <= $j] * (-1) ^ ($i + $j)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i + ($j - $j) * 2 <= $j]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m loc("<overlaps>":2:24)
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m loc("<overlaps>":2:58)
    %2 = marble.add %0, %1 : (!m, !m) -> !m loc("<overlaps>":2:24)
    %3 = marble.scale (#marble.scalar<"2">) %2 : !m loc("<overlaps>":2:19)
    %4 = marble.sum "a" : !marble.shape<["3"]> {
      marble.yield %3 : !m loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %4 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m loc("<overlaps>":2:29)
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m loc("<overlaps>":2:63)
    %2 = marble.add %0, %1 : (!m, !m) -> !m loc("<overlaps>":2:29)
    %3 = marble.scale (#marble.scalar<"3">) %2 : !m loc("<overlaps>":2:24)
    %4 = marble.scale (#marble.scalar<"2">) %3 : !m loc("<overlaps>":2:19)
    %5 = marble.sum "a" : !marble.shape<["3"]> {
      marble.yield %4 : !m loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %5 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["2", "N"], ["2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m loc("<overlaps>":2:25)
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !m loc("<overlaps>":2:59)
    %2 = marble.add %0, %1 : (!m, !m) -> !m loc("<overlaps>":2:25)
    %3 = marble.scale (#marble.scalar<"2">) %2 : !m loc("<overlaps>":2:20)
    %4 = marble.dsum "a" : !marble.shape<["2"]> {
      marble.yield %3 : !m loc("<overlaps>":2:20)
    } : !m1 loc("<overlaps>":2:1)
    marble.return %4 : !m1 loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "N"], ["2", "N"]>
!m2 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
!m3 = !marble.matrix<["N"], ["N"]>
!m4 = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m loc(callsite("<overlaps>":2:10 at "<overlaps>":9:2))
    %1 = marble.comp "i", "j" (#marble.scalar<"1">) : !m1 loc(callsite("<overlaps>":4:11 at "<overlaps>":9:10))
    %2 = marble.kron %0, %1 : (!m, !m1) -> !m2 loc("<overlaps>":9:2)
    %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : !m loc(callsite("<overlaps>":7:9 at "<overlaps>":9:18))
    %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m3 loc(callsite("<overlaps>":3:10 at "<overlaps>":9:33))
    %5 = marble.kron %3, %0, %4 : (!m, !m, !m3) -> !m2 loc("<overlaps>":9:18)
    %6 = marble.comp "i", "j" (#marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">) : !m4 loc(callsite("<overlaps>":6:11 at "<overlaps>":9:40))
    %7 = marble.comp "i", "j" (#marble.scalar<"1">) : !m3 loc(callsite("<overlaps>":5:10 at "<overlaps>":9:50))
    %8 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m3 loc(callsite("<overlaps>":8:9 at "<overlaps>":9:55))
    %9 = marble.matmul %7, %8 : (!m3, !m3) -> !m3 loc("<overlaps>":9:50)
    %10 = marble.kron %6, %9 : (!m4, !m3) -> !m2 loc("<overlaps>":9:40)
    %11 = marble.matmul %2, %5, %10 : (!m2, !m2, !m2) -> !m2 loc("<overlaps>":9:2)
    marble.return %11 : !m2 loc("<overlaps>":9:2)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["2"], ["2"]>
!m2 = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !m loc(callsite("<overlaps>":5:11 at "<overlaps>":8:1))
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : !m1 loc(callsite("<overlaps>":6:9 at "<overlaps>":8:8))
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m2 loc(callsite("<overlaps>":3:10 at "<overlaps>":8:15))
    %3 = marble.kron %1, %2 : (!m1, !m2) -> !m loc("<overlaps>":8:8)
    %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m1 loc(callsite("<overlaps>":2:10 at "<overlaps>":8:22))
    %5 = marble.comp "i", "j" (#marble.scalar<"1">) : !m2 loc(callsite("<overlaps>":4:10 at "<overlaps>":8:31))
    %6 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m2 loc(callsite("<overlaps>":7:9 at "<overlaps>":8:36))
    %7 = marble.matmul %5, %6 : (!m2, !m2) -> !m2 loc("<overlaps>":8:31)
    %8 = marble.kron %4, %7 : (!m1, !m2) -> !m loc("<overlaps>":8:22)
    %9 = marble.matmul %0, %3, %8 : (!m, !m, !m) -> !m loc("<overlaps>":8:1)
    marble.return %9 : !m loc("<overlaps>":8:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$a == $i]">) : !m loc("<overlaps>":2:19)
      %2 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i == $j]">) : !m loc("<overlaps>":2:53)
      %3 = marble.matmul %1, %2 : (!m, !m) -> !m loc("<overlaps>":2:19)
      marble.yield %3 : !m loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m loc("<overlaps>":2:53)
    %1 = marble.sum "a" : !marble.shape<["2"]> {
      %2 = marble.comp "i", "j" (#marble.scalar<"[$a == $i]">) : !m loc("<overlaps>":2:19)
      %3 = marble.matmul %2, %0 : (!m, !m) -> !m loc("<overlaps>":2:19)
      marble.yield %3 : !m loc("<overlaps>":2:19)
    } : !m loc("<overlaps>":2:1)
    marble.return %1 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($j - 1) ^ ($i + 1)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"2 ^ ($i + $j) * [2 ^ ($i + $j) < N]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2", "N"], ["2", "N"]>
!m1 = !marble.matrix<["2"], ["2"]>
!m2 = !marble.matrix<["N"], ["N"]>
!m3 = !marble.matrix<["2", "2"], ["2", "2"]>
!m4 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
!m5 = !marble.matrix<["2", "2", "2", "N"], ["2", "2", "2", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[($i.1, $i.2) == ($j.1, $j.2)]">) : !m loc("<overlaps>":2:184)
    %1 = marble.comp "i", "j" (#marble.scalar<"[not $i == $j]">) : !m1 loc("<overlaps>":2:230)
    %2 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m1 loc("<overlaps>":2:271)
    %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m1 loc("<overlaps>":2:488)
    %4 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m2 loc("<overlaps>":2:582)
    %5 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 <= $j.2]">) : !m3 loc("<overlaps>":2:631)
    %6 = marble.comp "i", "j" (#marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">) : !m3 loc("<overlaps>":2:753)
    %7 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m2 loc("<overlaps>":2:804)
    %8 = marble.kron %6, %7 : (!m3, !m2) -> !m4 loc("<overlaps>":2:753)
    %9 = marble.comp "i", "j" (#marble.scalar<"1">) : !m loc("<overlaps>":2:902)
    %10 = marble.dsum "a" : !marble.shape<["2"]> {
      %11 = marble.comp "i", "j" (#marble.scalar<"[($i.1, $i.2) == ($j.1, $j.2)] * ($i.1 + 1) * ($a + 1)">) : !m3 loc("<overlaps>":2:22)
      %12 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j] * ($a + 1)">) : !m2 loc("<overlaps>":2:91)
      %13 = marble.kron %11, %12 : (!m3, !m2) -> !m4 loc("<overlaps>":2:22)
      %14 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : !m1 loc("<overlaps>":2:137)
      %15 = marble.kron %14, %0 : (!m1, !m) -> !m4 loc("<overlaps>":2:137)
      %16 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1) * ($a + 1)">) : !m2 loc("<overlaps>":2:318)
      %17 = marble.kron %1, %2, %16 : (!m1, !m1, !m2) -> !m4 loc("<overlaps>":2:230)
      %18 = marble.comp "i", "j" (#marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)] * ($a + 1)">) : !m loc("<overlaps>":2:423)
      %19 = marble.kron %2, %18 : (!m1, !m) -> !m4 loc("<overlaps>":2:376)
      %20 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j] * ($a + 1)">) : !m1 loc("<overlaps>":2:525)
      %21 = marble.kron %3, %20, %4 : (!m1, !m1, !m2) -> !m4 loc("<overlaps>":2:488)
      %22 = marble.scale (#marble.scalar<"2">) %21 : !m4 loc("<overlaps>":2:483)
      %23 = marble.add %19, %22 : (!m4, !m4) -> !m4 loc("<overlaps>":2:376)
      %24 = marble.kron %5, %16 : (!m3, !m2) -> !m4 loc("<overlaps>":2:631)
      %25 = marble.kron %20, %9 : (!m1, !m) -> !m4 loc("<overlaps>":2:845)
      %26 = marble.scale (#marble.scalar<"2">) %25 : !m4 loc("<overlaps>":2:840)
      %27 = marble.matmul %13, %15, %17, %23, %24, %8, %26 : (!m4, !m4, !m4, !m4, !m4, !m4, !m4) -> !m4 loc("<overlaps>":2:22)
      marble.yield %27 : !m4 loc("<overlaps>":2:22)
    } : !m5 loc("<overlaps>":2:1)
    marble.return %10 : !m5 loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["2"], ["2"]>
!m1 = !marble.matrix<["2", "N"], ["2", "N"]>
!m2 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
!m3 = !marble.matrix<["N"], ["N"]>
!m4 = !marble.matrix<["2", "2"], ["2", "2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : !m loc("<overlaps>":2:26)
    %1 = marble.comp "i", "j" (#marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">) : !m1 loc("<overlaps>":2:73)
    %2 = marble.kron %0, %1 : (!m, !m1) -> !m2 loc("<overlaps>":2:26)
    %3 = marble.scale (#marble.scalar<"2">) %2 : !m2 loc("<overlaps>":2:21)
    %4 = marble.comp "i", "j" (#marble.scalar<"($j + 1) * [$i == $j]">) : !m loc("<overlaps>":2:129)
    %5 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m loc("<overlaps>":2:176)
    %6 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m3 loc("<overlaps>":2:213)
    %7 = marble.kron %4, %5, %6 : (!m, !m, !m3) -> !m2 loc("<overlaps>":2:129)
    %8 = marble.scale (#marble.scalar<"2">) %7 : !m2 loc("<overlaps>":2:124)
    %9 = marble.comp "i", "j" (#marble.scalar<"[not $i == $j]">) : !m loc("<overlaps>":2:252)
    %10 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 <= $j.2]">) : !m1 loc("<overlaps>":2:293)
    %11 = marble.kron %9, %10 : (!m, !m1) -> !m2 loc("<overlaps>":2:252)
    %12 = marble.comp "i", "j" (#marble.scalar<"1">) : !m4 loc("<overlaps>":2:499)
    %13 = marble.sum "a" : !marble.shape<["2"]> {
      %14 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j] * ($a + 1)">) : !m loc("<overlaps>":2:358)
      %15 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : !m loc("<overlaps>":2:405)
      %16 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($a + 1)">) : !m3 loc("<overlaps>":2:452)
      %17 = marble.kron %14, %15, %16 : (!m, !m, !m3) -> !m2 loc("<overlaps>":2:358)
      %18 = marble.add %11, %17 : (!m2, !m2) -> !m2 loc("<overlaps>":2:252)
      %19 = marble.kron %12, %16 : (!m4, !m3) -> !m2 loc("<overlaps>":2:499)
      %20 = marble.matmul %3, %8, %18, %19 : (!m2, !m2, !m2, !m2) -> !m2 loc("<overlaps>":2:21)
      marble.yield %20 : !m2 loc("<overlaps>":2:21)
    } : !m2 loc("<overlaps>":2:1)
    marble.return %13 : !m2 loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ (N - $i) * (-1) ^ (N + $j) * (N + 1) ^ 3 * [$i <= $j]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $i + $j == $j] * [$1 == $j] * ($j + 1)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$i == $1] * [$1 + 3 == $j + 5] * ($i + 2)">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)
// -----
!m = !marble.matrix<["N", "N"], ["N", "N"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sum $1 : Range N. [$1 - $j.1 + $i.1 == $i.1] * [$i.1 == $1] * [$i.2 == $j.2]">) : !m loc("<overlaps>":2:1)
    marble.return %0 : !m loc("<overlaps>":2:1)
  } loc("<overlaps>":1:1)
} loc("<overlaps>":1:1)

// CHECK: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N + 1"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"0">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x == $y]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"(sum $1 : Range 2. [$1 <= $i] * $1) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"-1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.matmul %0, %1, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %4 = marble.scale (#f3) %3 : !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$j <= $i]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     marble.return %2 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ (-1 * $i) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"(sum $1 : Range N. [$1 < $i]) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"(-1) ^ (-1 * $j) * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"(-1) ^ N">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.matmul %0, %1, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %4 = marble.scale (#f3) %3 : !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i * $i + -1 * 2 * $i) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"N">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.matmul %3, %1, %4 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %6 = marble.scale (#f4) %5 : !m
// CHECK-NEXT:     %7 = marble.add %2, %6 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %7 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"((sum $1 : Range N. [$1 < $j]) * -1 * $j * 2 + (sum $1 : Range N. [$1 < $j]) * -1 * $j * $j) * [$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"(sum $1 : Range N. [$1 < $j]) * $j * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"-1">
// CHECK-NEXT: #f5 = #marble.scalar<"(sum $1 : Range N. [$1 < $j]) * [$i == $j]">
// CHECK-NEXT: #f6 = #marble.scalar<"2">
// CHECK-NEXT: #f7 = #marble.scalar<"$i * $i * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.matmul %3, %0, %4 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %6 = marble.scale (#f4) %5 : !m
// CHECK-NEXT:     %7 = marble.comp "i", "j" (#f5) : !m
// CHECK-NEXT:     %8 = marble.matmul %0, %7 : (!m, !m) -> !m
// CHECK-NEXT:     %9 = marble.matmul %3, %8 : (!m, !m) -> !m
// CHECK-NEXT:     %10 = marble.scale (#f6) %9 : !m
// CHECK-NEXT:     %11 = marble.comp "i", "j" (#f7) : !m
// CHECK-NEXT:     %12 = marble.matmul %11, %8 : (!m, !m) -> !m
// CHECK-NEXT:     %13 = marble.add %2, %6, %10, %12, %5 : (!m, !m, !m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %13 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"1">
// CHECK-NEXT: #f3 = #marble.scalar<"(-1) ^ (-1 * $j) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.kron %4, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %6 = marble.matmul %2, %3, %5 : (!m2, !m2, !m2) -> !m2
// CHECK-NEXT:     marble.return %6 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ $i * ($i + 2) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"1">
// CHECK-NEXT: #f3 = #marble.scalar<"(-1) ^ (-1 * $j) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %5 = marble.kron %4, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %6 = marble.matmul %2, %3, %5 : (!m2, !m2, !m2) -> !m2
// CHECK-NEXT:     marble.return %6 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "2", "N"], ["2", "N", "2"]>
// CHECK-NEXT: !m4 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m5 = !marble.matrix<["2", "N", "2"], ["2", "N", "2"]>
// CHECK-NEXT: !m6 = !marble.matrix<["2", "N", "2"], ["2", "2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i.1 == $j.1] * [$i.3 == $j.2] * [$i.2 == $j.3]">
// CHECK-NEXT: #f3 = #marble.scalar<"1">
// CHECK-NEXT: #f4 = #marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.3] * [$i.3 == $j.2]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f) : !m1
// CHECK-NEXT:     %3 = marble.kron %0, %1, %2 : (!m, !m, !m1) -> !m2
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f2) : !m3
// CHECK-NEXT:     %5 = marble.comp "i", "j" (#f3) : !m4
// CHECK-NEXT:     %6 = marble.kron %5, %1 : (!m4, !m) -> !m5
// CHECK-NEXT:     %7 = marble.comp "i", "j" (#f4) : !m6
// CHECK-NEXT:     %8 = marble.matmul %3, %4, %6, %7 : (!m2, !m3, !m5, !m6) -> !m2
// CHECK-NEXT:     marble.return %8 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"$i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"$j * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.matmul %1, %3 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.add %2, %4 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %5 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"0">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"2">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.scale (#f1) %2 : !m
// CHECK-NEXT:     %4 = marble.add %1, %3 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK-NEXT: !m2 = !marble.matrix<["(N - 1) ^ 2 + 1"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"exp($i) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"phase(($i + 1) * $j, N)">
// CHECK-NEXT: #f3 = #marble.scalar<"exp($j) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %4 = marble.matmul %0, %1, %2, %3 : (!m, !m1, !m2, !m) -> !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK-NEXT: !m2 = !marble.matrix<["(N - 1) ^ 2 + 1"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"exp($i) * exp(2 * $i) * (-1) ^ $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"phase(($i + 1) * $j, N)">
// CHECK-NEXT: #f3 = #marble.scalar<"exp($j) * exp($j) * (-1) ^ $j * [$i == $j]">
// CHECK-NEXT: #f4 = #marble.scalar<"-1">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %4 = marble.matmul %0, %1, %2, %3 : (!m, !m1, !m2, !m) -> !m
// CHECK-NEXT:     %5 = marble.scale (#f4) %4 : !m
// CHECK-NEXT:     marble.return %5 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["(N - 1) ^ 2 + 1"]>
// CHECK-NEXT: !m2 = !marble.matrix<["(N - 1) ^ 2 + 1"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i * $i + 1 - 1 == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i + 1 <= $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"(-1) ^ $j * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f3) : !m
// CHECK-NEXT:     %4 = marble.matmul %0, %1, %2, %3 : (!m, !m1, !m2, !m) -> !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"3">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.scale (#f1) %2 : !m
// CHECK-NEXT:     %4 = marble.add %1, %3 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.scale (#f3) %4 : !m
// CHECK-NEXT:     marble.return %5 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"3">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"6">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.scale (#f1) %0 : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.scale (#f1) %2 : !m
// CHECK-NEXT:     %4 = marble.add %1, %3 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.scale (#f3) %4 : !m
// CHECK-NEXT:     marble.return %5 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x == $y]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[$i < $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x", "y" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m1
// CHECK-NEXT:     %4 = marble.kron %0, %3 : (!m, !m1) -> !m2
// CHECK-NEXT:     %5 = marble.add %2, %4 : (!m2, !m2) -> !m2
// CHECK-NEXT:     %6 = marble.scale (#f3) %5 : !m2
// CHECK-NEXT:     marble.return %6 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: !m4 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: #f1 = #marble.scalar<"1">
// CHECK-NEXT: #f2 = #marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">
// CHECK-NEXT: #f3 = #marble.scalar<"($j + 1) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m3
// CHECK-NEXT:     %4 = marble.comp "i", "j" (#f1) : !m4
// CHECK-NEXT:     %5 = marble.comp "i", "j" (#f3) : !m4
// CHECK-NEXT:     %6 = marble.matmul %4, %5 : (!m4, !m4) -> !m4
// CHECK-NEXT:     %7 = marble.kron %3, %6 : (!m3, !m4) -> !m2
// CHECK-NEXT:     %8 = marble.matmul %2, %7 : (!m2, !m2) -> !m2
// CHECK-NEXT:     marble.return %8 : !m2
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: #f2 = #marble.scalar<"($j + 1) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m1
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f) : !m2
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m2
// CHECK-NEXT:     %4 = marble.matmul %2, %3 : (!m2, !m2) -> !m2
// CHECK-NEXT:     %5 = marble.kron %1, %4 : (!m1, !m2) -> !m
// CHECK-NEXT:     %6 = marble.matmul %0, %5 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %6 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"[$a == $i] * [$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"($a + 1) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.sum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       %2 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:       %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:       %4 = marble.matmul %2, %0, %3 : (!m, !m, !m) -> !m
// CHECK-NEXT:       marble.yield %4 : !m
// CHECK-NEXT:     } : !m
// CHECK-NEXT:     marble.return %1 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: #f = #marble.scalar<"1">
// CHECK-NEXT: #f1 = #marble.scalar<"($j + 1) * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($j - 1) ^ $i">
// CHECK-NEXT: #f1 = #marble.scalar<"($j - 1) ^ 1 * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"2 ^ $i * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[2 ^ $i * 2 ^ $j < N]">
// CHECK-NEXT: #f2 = #marble.scalar<"2 ^ $j * [$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.matmul %0, %1, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:     marble.return %3 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
// CHECK-NEXT: !m4 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: !m5 = !marble.matrix<["2", "2", "2", "N"], ["2", "2", "2", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$x1 == $y1] * ($x1 + 1)">
// CHECK-NEXT: #f1 = #marble.scalar<"[$x2 == $y2] * ($x2 + 1)">
// CHECK-NEXT: #f2 = #marble.scalar<"($x3 + 1) * [$x3 == $y3]">
// CHECK-NEXT: #f3 = #marble.scalar<"[$x4 == $y4] * ($x4 + 1)">
// CHECK-NEXT: #f4 = #marble.scalar<"($x5 + 1) * [$x5 == $y5]">
// CHECK-NEXT: #f5 = #marble.scalar<"[$x6 == $y6] * ($x6 + 1)">
// CHECK-NEXT: #f6 = #marble.scalar<"[not $i == $j]">
// CHECK-NEXT: #f7 = #marble.scalar<"($j + 1) * [$i == $j]">
// CHECK-NEXT: #f8 = #marble.scalar<"[$x3 <= $y3]">
// CHECK-NEXT: #f9 = #marble.scalar<"[not ($x5.1, $x5.2) == ($y5.1, $y5.2)]">
// CHECK-NEXT: #f10 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f11 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f12 = #marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">
// CHECK-NEXT: #f13 = #marble.scalar<"($y6 + 1) * [$x6 == $y6]">
// CHECK-NEXT: #f14 = #marble.scalar<"1">
// CHECK-NEXT: #f15 = #marble.scalar<"2">
// CHECK-NEXT: #f16 = #marble.scalar<"[$x7 == $y7] * ($x7 + 1)">
// CHECK-NEXT: #f17 = #marble.scalar<"($y7 + 1) * [$x7 == $y7]">
// CHECK-NEXT: #f18 = #marble.scalar<"2 ^ 2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "x1", "y1" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "x2", "y2" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "x3", "y3" (#f2) : !m
// CHECK-NEXT:     %4 = marble.comp "x4", "y4" (#f3) : !m
// CHECK-NEXT:     %5 = marble.matmul %3, %4 : (!m, !m) -> !m
// CHECK-NEXT:     %6 = marble.comp "x5", "y5" (#f4) : !m
// CHECK-NEXT:     %7 = marble.comp "x6", "y6" (#f5) : !m
// CHECK-NEXT:     %8 = marble.matmul %2, %5, %6, %4, %7 : (!m, !m, !m, !m, !m) -> !m
// CHECK-NEXT:     %9 = marble.comp "i", "j" (#f6) : !m
// CHECK-NEXT:     %10 = marble.matmul %0, %9 : (!m, !m) -> !m
// CHECK-NEXT:     %11 = marble.comp "i", "j" (#f7) : !m
// CHECK-NEXT:     %12 = marble.matmul %10, %11 : (!m, !m) -> !m
// CHECK-NEXT:     %13 = marble.comp "x3", "y3" (#f8) : !m1
// CHECK-NEXT:     %14 = marble.comp "x4", "y4" (#f3) : !m1
// CHECK-NEXT:     %15 = marble.matmul %13, %14 : (!m1, !m1) -> !m1
// CHECK-NEXT:     %16 = marble.kron %11, %15 : (!m, !m1) -> !m2
// CHECK-NEXT:     %17 = marble.comp "x5", "y5" (#f9) : !m2
// CHECK-NEXT:     %18 = marble.matmul %16, %17 : (!m2, !m2) -> !m2
// CHECK-NEXT:     %19 = marble.kron %12, %18 : (!m, !m2) -> !m3
// CHECK-NEXT:     %20 = marble.comp "i", "j" (#f10) : !m
// CHECK-NEXT:     %21 = marble.comp "i", "j" (#f11) : !m
// CHECK-NEXT:     %22 = marble.kron %20, %21 : (!m, !m) -> !m4
// CHECK-NEXT:     %23 = marble.comp "i", "j" (#f12) : !m4
// CHECK-NEXT:     %24 = marble.matmul %22, %23 : (!m4, !m4) -> !m4
// CHECK-NEXT:     %25 = marble.comp "i", "j" (#f11) : !m1
// CHECK-NEXT:     %26 = marble.matmul %14, %25 : (!m1, !m1) -> !m1
// CHECK-NEXT:     %27 = marble.kron %24, %26 : (!m4, !m1) -> !m3
// CHECK-NEXT:     %28 = marble.comp "x6", "y6" (#f13) : !m
// CHECK-NEXT:     %29 = marble.comp "i", "j" (#f14) : !m2
// CHECK-NEXT:     %30 = marble.kron %28, %29 : (!m, !m2) -> !m3
// CHECK-NEXT:     %31 = marble.matmul %19, %27, %30 : (!m3, !m3, !m3) -> !m3
// CHECK-NEXT:     %32 = marble.kron %8, %31 : (!m, !m3) -> !m5
// CHECK-NEXT:     %33 = marble.scale (#f15) %32 : !m5
// CHECK-NEXT:     %34 = marble.comp "x7", "y7" (#f16) : !m
// CHECK-NEXT:     %35 = marble.matmul %2, %34, %5, %4, %7 : (!m, !m, !m, !m, !m) -> !m
// CHECK-NEXT:     %36 = marble.comp "x7", "y7" (#f17) : !m
// CHECK-NEXT:     %37 = marble.matmul %11, %36, %21 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %38 = marble.kron %10, %37 : (!m, !m) -> !m4
// CHECK-NEXT:     %39 = marble.matmul %38, %23 : (!m4, !m4) -> !m4
// CHECK-NEXT:     %40 = marble.comp "i", "j" (#f7) : !m1
// CHECK-NEXT:     %41 = marble.matmul %15, %40, %26 : (!m1, !m1, !m1) -> !m1
// CHECK-NEXT:     %42 = marble.kron %39, %41 : (!m4, !m1) -> !m3
// CHECK-NEXT:     %43 = marble.matmul %42, %30 : (!m3, !m3) -> !m3
// CHECK-NEXT:     %44 = marble.kron %35, %43 : (!m, !m3) -> !m5
// CHECK-NEXT:     %45 = marble.scale (#f18) %44 : !m5
// CHECK-NEXT:     %46 = marble.add %33, %45 : (!m5, !m5) -> !m5
// CHECK-NEXT:     marble.return %46 : !m5
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["2"], ["2"]>
// CHECK-NEXT: !m1 = !marble.matrix<["2", "N"], ["2", "N"]>
// CHECK-NEXT: !m2 = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m3 = !marble.matrix<["2", "2", "N"], ["2", "2", "N"]>
// CHECK-NEXT: !m4 = !marble.matrix<["2", "2"], ["2", "2"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($i + 1)">
// CHECK-NEXT: #f1 = #marble.scalar<"($j + 1) * [$i == $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"[not $i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"[not ($i.1, $i.2) == ($j.1, $j.2)]">
// CHECK-NEXT: #f4 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f5 = #marble.scalar<"1">
// CHECK-NEXT: #f6 = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: #f7 = #marble.scalar<"2 ^ 2 * 3">
// CHECK-NEXT: #f8 = #marble.scalar<"[$i <= $j] * ($a + 1)">
// CHECK-NEXT: #f9 = #marble.scalar<"[$i == $j] * ($a + 1)">
// CHECK-NEXT: #f10 = #marble.scalar<"2 ^ 2">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     %3 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %4 = marble.matmul %2, %3 : (!m, !m) -> !m
// CHECK-NEXT:     %5 = marble.comp "i", "j" (#f3) : !m1
// CHECK-NEXT:     %6 = marble.comp "i", "j" (#f4) : !m
// CHECK-NEXT:     %7 = marble.comp "i", "j" (#f4) : !m2
// CHECK-NEXT:     %8 = marble.matmul %7, %7 : (!m2, !m2) -> !m2
// CHECK-NEXT:     %9 = marble.kron %6, %8 : (!m, !m2) -> !m1
// CHECK-NEXT:     %10 = marble.matmul %5, %9 : (!m1, !m1) -> !m1
// CHECK-NEXT:     %11 = marble.kron %4, %10 : (!m, !m1) -> !m3
// CHECK-NEXT:     %12 = marble.comp "i", "j" (#f5) : !m4
// CHECK-NEXT:     %13 = marble.comp "i", "j" (#f6) : !m2
// CHECK-NEXT:     %14 = marble.kron %12, %13 : (!m4, !m2) -> !m3
// CHECK-NEXT:     %15 = marble.matmul %11, %14 : (!m3, !m3) -> !m3
// CHECK-NEXT:     %16 = marble.scale (#f7) %15 : !m3
// CHECK-NEXT:     %17 = marble.sum "a" : !marble.shape<["2"]> {
// CHECK-NEXT:       %20 = marble.comp "i", "j" (#f8) : !m
// CHECK-NEXT:       %21 = marble.matmul %2, %20 : (!m, !m) -> !m
// CHECK-NEXT:       %22 = marble.comp "i", "j" (#f9) : !m
// CHECK-NEXT:       %23 = marble.matmul %6, %22 : (!m, !m) -> !m
// CHECK-NEXT:       %24 = marble.comp "i", "j" (#f9) : !m2
// CHECK-NEXT:       %25 = marble.matmul %7, %24 : (!m2, !m2) -> !m2
// CHECK-NEXT:       %26 = marble.kron %23, %25 : (!m, !m2) -> !m1
// CHECK-NEXT:       %27 = marble.matmul %5, %26 : (!m1, !m1) -> !m1
// CHECK-NEXT:       %28 = marble.kron %21, %27 : (!m, !m1) -> !m3
// CHECK-NEXT:       %29 = marble.kron %12, %24 : (!m4, !m2) -> !m3
// CHECK-NEXT:       %30 = marble.matmul %28, %29 : (!m3, !m3) -> !m3
// CHECK-NEXT:       marble.yield %30 : !m3
// CHECK-NEXT:     } : !m3
// CHECK-NEXT:     %18 = marble.scale (#f10) %17 : !m3
// CHECK-NEXT:     %19 = marble.add %16, %18 : (!m3, !m3) -> !m3
// CHECK-NEXT:     marble.return %19 : !m3
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"(-1) ^ (-1 * $i) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i <= $j]">
// CHECK-NEXT: #f2 = #marble.scalar<"(-1) ^ $j * [$i == $j]">
// CHECK-NEXT: #f3 = #marble.scalar<"(N + 1) ^ 3">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.comp "i", "j" (#f2) : !m
// CHECK-NEXT:     %3 = marble.matmul %0, %1, %2 : (!m, !m, !m) -> !m
// CHECK-NEXT:     %4 = marble.scale (#f3) %3 : !m
// CHECK-NEXT:     marble.return %4 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j] * ($j + 1)">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     marble.return %0 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: #f = #marble.scalar<"($i + 2) * [$i == $j]">
// CHECK-NEXT: #f1 = #marble.scalar<"[$i == $j + 2]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.comp "i", "j" (#f1) : !m
// CHECK-NEXT:     %2 = marble.matmul %0, %1 : (!m, !m) -> !m
// CHECK-NEXT:     marble.return %2 : !m
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK: // -----
// CHECK-NEXT: !m = !marble.matrix<["N"], ["N"]>
// CHECK-NEXT: !m1 = !marble.matrix<["N", "N"], ["N", "N"]>
// CHECK-NEXT: #f = #marble.scalar<"[$i == $j]">
// CHECK-NEXT: module {
// CHECK-NEXT:   marble.program "N >= 1" {
// CHECK-NEXT:     %0 = marble.comp "i", "j" (#f) : !m
// CHECK-NEXT:     %1 = marble.kron %0, %0 : (!m, !m) -> !m1
// CHECK-NEXT:     marble.return %1 : !m1
// CHECK-NEXT:   }
// CHECK-NEXT: }
