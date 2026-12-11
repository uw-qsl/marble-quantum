// A complex diagonal, 2 + e^(2πi·i/3), is the per-value loader's: its angles are a modulus and an argument, written
// by the value's parts (ExactExprs::real_form), so that each is decided and written as its correctly
// rounded double or a multiple of π: no abs, arg or root in its exact form, its arguments ±π/6 folded;
// the unitary file beside each, and δ in the report. The seven comprehension rules are excluded because scale split
// gives diag(2) + diag(phase(i, 3)), leaving no per-value loader to test.
// RUN: rm -rf %t.d && marblec %s -p n=3,5 --without-rule='side cut' --without-rule='bitwise brackets' --without-rule='scale extraction' --without-rule='diagonal factors' --without-rule='scale split' --without-rule='Kronecker split' --without-rule='image extraction' -o %t.d 2>&1 | FileCheck %s --check-prefix=WARN
// RUN: FileCheck %s --input-file=%t.d/n=5.qasm --implicit-check-not=abs --implicit-check-not=arg --implicit-check-not=conj --implicit-check-not=max
// RUN: FileCheck %s --input-file=%t.d/n=3.qasm --implicit-check-not=abs --implicit-check-not=arg --implicit-check-not=conj --implicit-check-not=max
// RUN: FileCheck %s --check-prefix=REPORT --input-file=%t.d/report.json

// WARN: warning: fallback: the piece
// CHECK: OPENQASM 3.0;
// CHECK: ry({{[0-9.e-]+}}) a0[0]; // {{.*}}arccos(1/3 * sqrt(3))
// CHECK: rz({{pi/[0-9]+|pi\*[0-9]+/[0-9]+|0.0}}) a0[0];
// REPORT: "realization": "per-value loader⟨diagonal⟩"
// REPORT: "unitaryFile": "n=3.unitary.qasm"
// REPORT: "refusal": null
// REPORT: "delta": {
// REPORT-NEXT: "printed": "{{[0-9.]+e-1[5-7]}}"
// REPORT: "unitaryFile": "n=5.unitary.qasm"
// REPORT: "refusal": null
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (phase($i, 3) + 2)">) : !m
    marble.return %0 : !m
  }
}
