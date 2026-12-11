// One site of each convention of the table in each state its program can have it in: proved,
// witnessed with the point quoted, undecided because a const's value decides it (at check), and decided where the const's
// value is given (eval and compile: consts="c=1/2", consts="c=0").
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.check.json' 2> /dev/null
// RUN: FileCheck %s --check-prefix=CHECK < %t.check.json
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.half.json consts="c=1/2"' 2> /dev/null
// RUN: FileCheck %s --check-prefix=HALF < %t.half.json
// RUN: marble-opt %s --marble-obligations='exploratory=true report=%t.zero.json consts="c=0"' 2> /dev/null
// RUN: FileCheck %s --check-prefix=ZERO < %t.zero.json

// CHECK: {"guards": [
// CHECK-NEXT: {"guard": "[i < j]", "within": null},
// CHECK-NEXT: {"guard": "[i >= 1]", "within": null}
// CHECK-NEXT: ], "obligations": [
// CHECK: "code": "zero", {{.*}}"site": "1 / (i + 1)", "obligation": "i + 1 != 0", "state": "proved"
// CHECK: "code": "zero", {{.*}}"site": "log(i)", "obligation": "i != 0", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0"}
// CHECK: "code": "zero", {{.*}}"site": "log(i + 1)", "obligation": "i + 1 != 0", "state": "proved"
// CHECK: "code": "zero", {{.*}}"site": "1 / c", "obligation": "c != 0", "state": "undecided"
// CHECK: "code": "zero", {{.*}}"site": "c ^ (i - j)", "obligation": "i - j >= 0 or c != 0", "state": "undecided"
// CHECK: "code": "zero", {{.*}}"site": "0.5 ^ (i - j)", "obligation": "i - j >= 0 or 0.5 != 0", "state": "proved"
// CHECK: "code": "modulus", {{.*}}"site": "i div M", "obligation": "M != 0", "state": "witnessed", "path": null, "witness": {"M": "0"}
// CHECK: "code": "modulus", {{.*}}"site": "i mod (M + 1)", "obligation": "M + 1 != 0", "state": "proved"
// CHECK: "code": "modulus", {{.*}}"site": "phase(i, M)", "obligation": "M != 0", "state": "witnessed", "path": null, "witness": {"M": "0"}
// CHECK: "code": "modulus", {{.*}}"site": "i div 2", "obligation": "2 != 0", "state": "proved"
// CHECK: "code": "shift", {{.*}}"site": "j << 1 - n", "obligation": "1 - n >= 0", "state": "witnessed", "path": null, "witness": {"n": "2"}
// CHECK: "code": "shift", {{.*}}"site": "j << 2", "obligation": "2 >= 0", "state": "proved"
// CHECK: "code": "position", {{.*}}"site": "i >> 0 & 1", "obligation": "0 <= 0 < the width of the range of i", "state": "proved"
// CHECK: "code": "position", {{.*}}"site": "i >> n & 1", "obligation": "0 <= n < the width of the range of i", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0"}
// CHECK: "code": "position", {{.*}}"site": "j xor 1 << n", "obligation": "0 <= n < the width of the range of j", "state": "witnessed", "path": null, "witness": {"n": "1", "j": "0"}
// CHECK: "code": "position", {{.*}}"site": "j xor 1 << 0", "obligation": "0 <= 0 < the width of the range of j", "state": "proved"
// CHECK: "code": "parity", {{.*}}"site": "parity(i + j)", "obligation": "i + j >= 0", "state": "proved"
// CHECK: "code": "parity", {{.*}}"site": "parity(i - j)", "obligation": "i - j >= 0", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0", "j": "1"}
// CHECK: "code": "zero", {{.*}}"site": "i ^ (i - j)", "obligation": "i - j >= 0 or i != 0", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0", "j": "1"}
// An integer power's negative exponent is an obligation, proved by a variable's range or by the base 1 or -1.
// CHECK: "code": "power", {{.*}}"site": "2 ^ i", "obligation": "i >= 0", "state": "proved"
// CHECK: "code": "power", {{.*}}"site": "(-1) ^ (i - j)", "obligation": "i - j >= 0", "state": "proved"
// CHECK: "code": "zero", {{.*}}"site": "1 / (j - i)", "obligation": "j - i != 0", "state": "proved"
// CHECK: "code": "lookup", {{.*}}"site": "st[i mod 5]", "obligation": "each index of st[...] is a value of the table's index type", "state": "proved"
// CHECK: "code": "modulus", {{.*}}"site": "i mod 5", "obligation": "5 != 0", "state": "proved"
// CHECK: "code": "lookup", {{.*}}"site": "st[i]", "obligation": "each index of st[...] is a value of the table's index type", "state": "witnessed", "path": null, "witness": {"n": "3", "i": "5"}
// A number power's base 1.0 * i is i's question, under its guard; 1 + [b] is at least 1 by its range (an integer by its
// form); a negative constant exponent asks b != 0 alone; a fraction is no index of a table.
// CHECK: "code": "zero", {{.*}}"site": "i ^ -1", "obligation": "i != 0", "state": "proved", "path": 1
// CHECK: "code": "zero", {{.*}}"site": "1 / (1 + [i < 2])", "obligation": "1 + [i < 2] != 0", "state": "proved"
// CHECK: "code": "zero", {{.*}}"site": "i ^ -1", "obligation": "i != 0", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0"}
// CHECK: "code": "lookup", {{.*}}"site": "st[i / 2]", "obligation": "each index of st[...] is a value of the table's index type", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "1"}
// HALF: "code": "zero", {{.*}}"site": "1 / c", "obligation": "c != 0", "state": "proved"
// HALF: "code": "zero", {{.*}}"site": "c ^ (i - j)", "obligation": "i - j >= 0 or c != 0", "state": "proved"
// ZERO: "code": "zero", {{.*}}"site": "1 / c", "obligation": "c != 0", "state": "witnessed", "path": null, "witness": {}
// ZERO: "code": "zero", {{.*}}"site": "c ^ (i - j)", "obligation": "i - j >= 0 or c != 0", "state": "witnessed", "path": null, "witness": {"n": "1", "i": "0", "j": "1"}
!m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
module {
  marble.program "n >= 1, M >= 0" {
    marble.const @c
    marble.table @st : index ["5"] = ["0", "1", "2", "3", "4"]
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i + 1)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"log($i)">) : !m
    %2 = marble.comp "i", "j" (#marble.scalar<"log($i + 1)">) : !m
    %3 = marble.comp "i", "j" (#marble.scalar<"1 / @c">) : !m
    %4 = marble.comp "i", "j" (#marble.scalar<"@c ^ ($i - $j)">) : !m
    %5 = marble.comp "i", "j" (#marble.scalar<"0.5 ^ ($i - $j)">) : !m
    %6 = marble.comp "i", "j" (#marble.scalar<"$i div M">) : !m
    %7 = marble.comp "i", "j" (#marble.scalar<"$i mod (M + 1)">) : !m
    %8 = marble.comp "i", "j" (#marble.scalar<"phase($i, M)">) : !m
    %9 = marble.comp "i", "j" (#marble.scalar<"$i div 2">) : !m
    %10 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j << (1 - n))]">) : !m
    %11 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j << 2)]">) : !m
    %12 = marble.comp "i", "j" (#marble.scalar<"($i >> 0) & 1">) : !m
    %13 = marble.comp "i", "j" (#marble.scalar<"($i >> n) & 1">) : !m
    %14 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j xor (1 << n))]">) : !m
    %15 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j xor (1 << 0))]">) : !m
    %16 = marble.comp "i", "j" (#marble.scalar<"parity($i + $j)">) : !m
    %17 = marble.comp "i", "j" (#marble.scalar<"parity($i - $j)">) : !m
    %18 = marble.comp "i", "j" (#marble.scalar<"(1.0 * $i) ^ ($i - $j)">) : !m
    %19 = marble.comp "i", "j" (#marble.scalar<"2 ^ $i">) : !m
    %20 = marble.comp "i", "j" (#marble.scalar<"(-1) ^ ($i - $j)">) : !m
    %21 = marble.comp "i", "j" (#marble.scalar<"if $i < $j then 1 / ($j - $i) else 0">) : !m
    %22 = marble.comp "i", "j" (#marble.scalar<"@st[$i mod 5]">) : !m
    %23 = marble.comp "i", "j" (#marble.scalar<"@st[$i]">) : !m
    %24 = marble.comp "i", "j" (#marble.scalar<"[$i >= 1] * (1.0 * $i) ^ -1">) : !m
    %25 = marble.comp "i", "j" (#marble.scalar<"1 / (1 + [$i < 2])">) : !m
    %26 = marble.comp "i", "j" (#marble.scalar<"(1.0 * $i) ^ -1">) : !m
    %27 = marble.comp "i", "j" (#marble.scalar<"@st[$i / 2]">) : !m
    %28 = marble.add %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27 : (!m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m, !m) -> !m
    marble.return %28 : !m
  }
}
