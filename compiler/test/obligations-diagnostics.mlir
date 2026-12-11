// The policy of the obligations: a witnessed obligation is an error, a lookup
// outside its table a warning that shows the band as a guard, an undecided one a warning (an error under strict), a
// proved one nothing; `exploratory` turns the errors into warnings. One diagnostic per site, at its comprehension.
// RUN: not marble-opt %s --marble-obligations 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: marble-opt %s --marble-obligations='exploratory=true' 2>&1 | FileCheck %s --check-prefix=EXPLORATORY
// RUN: not marble-opt %s --marble-obligations='strict=true' 2>&1 | FileCheck %s --check-prefix=STRICT
// RUN: marble-opt %s --marble-obligations='strict=true exploratory=true' 2>&1 | FileCheck %s --check-prefix=BOTH

// DEFAULT: obligations-diagnostics.mlir:{{[0-9]+}}:{{[0-9]+}}: error: zero: `1 / (i - j)` reaches the convention "s / 0 = 0" at N = 1, i = 0, j = 0; the obligation is i - j != 0
// DEFAULT: obligations-diagnostics.mlir:{{[0-9]+}}:{{[0-9]+}}: warning: lookup: `st[i - j + 2]` reaches the convention "a lookup outside its table is 0" at N = 4, i = 0, j = 3; the obligation is each index of st[...] is a value of the table's index type; write the band as a guard: `[i - j + 2 >= 0 and i - j + 2 < 5] * st[i - j + 2]`
// DEFAULT: obligations-diagnostics.mlir:{{[0-9]+}}:{{[0-9]+}}: warning: zero: `1 / w[i mod 3]` may reach the convention "s / 0 = 0": w[i mod 3] != 0 is not proved (it depends on a const's value or a scalar table's entries
// DEFAULT-NOT: see current operation
// DEFAULT-NOT: warning: modulus
// DEFAULT-NOT: error: modulus

// EXPLORATORY: warning: zero: `1 / (i - j)`
// EXPLORATORY-NOT: error:

// STRICT: error: zero: `1 / w[i mod 3]` may reach
// BOTH: warning: zero: `1 / (i - j)`
// BOTH: warning: zero: `1 / w[i mod 3]` may reach
// BOTH-NOT: error:
!m = !marble.matrix<["N"], ["N"]>
module {
  marble.program "N >= 1" {
    marble.table @w : scalar ["3"] = ["1", "2", "0"]
    marble.table @st : index ["5"] = ["0", "1", "2", "3", "4"]
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - $j)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"@st[$i - $j + 2]">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"1 / @w{$i mod 3}">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"@st[$i mod 5]">) : !m
    %4 = marble.add %0, %1, %2, %3 : (!m, !m, !m, !m) -> !m
    marble.return %4 : !m
  }
}
