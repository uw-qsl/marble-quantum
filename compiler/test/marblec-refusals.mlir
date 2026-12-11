// marblec's command line and its refusals: a malformed -p or -c is status 2 with its reason; a target that is not a natural
// number in decimal digits, a parameter given no size, a program that does not parse, and a module that is not one
// program are status 1 with the compiler's diagnostic, and no file is written.
// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: not marblec %s -p n 2>&1 | FileCheck %s --check-prefix=NOEQ
// RUN: not marblec %s -c =3 2>&1 | FileCheck %s --check-prefix=NONAME
// RUN: not marblec %s -p n=6/2 -o %t.d/a 2>&1 | FileCheck %s --check-prefix=FRACTION
// RUN: not marblec %s -p n= -o %t.d/b 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: not marblec %s.missing 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: echo 'module { nonsense' | not marblec -o %t.d/c 2>&1 | FileCheck %s --check-prefix=PARSE
// RUN: echo 'module {}' | not marblec -o %t.d/d 2>&1 | FileCheck %s --check-prefix=PROGRAM
// RUN: ls %t.d | count 0

// NOEQ: marblec: -p n: expected name=size
// NONAME: marblec: -c =3: expected name=value
// FRACTION: the target n = 6/2: a size is a natural number, in decimal digits
// EMPTY: the target n = : a size is a natural number
// MISSING: marblec: {{.*}}marblec-refusals.mlir.missing
// PARSE: error
// PROGRAM: the module holds one marble.program
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
