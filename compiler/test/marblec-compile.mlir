// marblec against the pipeline: a QASM file per target size, named from the target, beginning with the OpenQASM 3
// header; the report names it; the same bytes twice; --no-lower writes none.
// RUN: rm -rf %t.d %t.e %t.f && marblec %s -p n=2,4 -o %t.d
// RUN: head -1 %t.d/n=2.qasm | FileCheck %s --check-prefix=HEAD
// RUN: head -1 %t.d/n=4.qasm | FileCheck %s --check-prefix=HEAD
// RUN: FileCheck %s --check-prefix=REPORT --input-file=%t.d/report.json
// RUN: marblec %s -p n=2,4 -o %t.e && diff -r %t.d %t.e
// RUN: marblec %s -p n=2 --no-lower -o %t.f && ls %t.f | FileCheck %s --check-prefix=ONLY --implicit-check-not=qasm
// RUN: rm -rf %t.s && not marblec %s -p n=2 --strict -o %t.s 2>&1 | FileCheck %s --check-prefix=STRICT
// RUN: ls %t.s | FileCheck %s --check-prefix=WRITTEN
// RUN: rm -rf %t.file && touch %t.file && not marblec %s -p n=2 -o %t.file/out 2>&1 | FileCheck %s --check-prefix=BADDIR

// HEAD: OPENQASM 3.0;
// REPORT: "frontier": [
// REPORT: "file": "n=2.qasm"
// REPORT: "file": "n=4.qasm"
// ONLY: report.json
// 1 / (i + 1) on the diagonal is the per-value loader's, a fallback (i + 1 is comparator values', and i·i + 1 the
// product of two of them plus I): under --strict its
// warning is an error, the files still written.
// STRICT: error: fallback: the piece
// WRITTEN: n=2.qasm
// WRITTEN: report.json
// An -o that cannot be made is an error naming it, not an abort.
// BADDIR: marblec: cannot create {{.*}}.file/out
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 1 / ($i + 1)">) : !m
    marble.return %0 : !m
  }
}
