// marblec: report.json and one file per target size, named from the target; the target sizes
// are the Cartesian product of the -p values, repeated or comma-separated; the program from a file or from stdin; the
// default directory is the current one; -c, --lenient and --no-lower are read into the request (--strict:
// marblec-compile.mlir).
// RUN: rm -rf %t.d %t.e %t.g && mkdir -p %t.g
// RUN: marblec %s -p n=5 -p n=6 -p m=2 -c t=1/2 -o %t.d
// RUN: FileCheck %s --check-prefix=PRODUCT --input-file=%t.d/report.json
// RUN: marblec -p n=7,8 -p m=1 -c t=0.3 --lenient --no-lower -o %t.e < %s
// RUN: FileCheck %s --check-prefix=STDIN --input-file=%t.e/report.json
// RUN: cd %t.g && marblec %s -p n=1 -p m=1 -c t=1
// RUN: FileCheck %s --check-prefix=CURRENT --input-file=%t.g/report.json

// PRODUCT: "targets": [
// PRODUCT-NEXT: {
// PRODUCT-NEXT: "m": "2",
// PRODUCT-NEXT: "n": "5"
// PRODUCT: "m": "2",
// PRODUCT-NEXT: "n": "6"
// STDIN: "m": "1",
// STDIN-NEXT: "n": "7"
// STDIN: "m": "1",
// STDIN-NEXT: "n": "8"
// CURRENT: "n": "1"
!m = !marble.matrix<["n"], ["m"]>
module {
  marble.program "n >= 1, m >= 1" {
    marble.const @t
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
