// A const's value is an exact number as a program writes it, an expression of numbers and the number functions too:
// here c = exp(0) and d = 1/2 + phase(1,8), the second item read whole although it holds a comma. c - 1 is 0 with the
// values given (a warning, by data); a name, a const or a condition is no value.
// RUN: marble-opt %s --marble-obligations='compile=true data=true consts=c=exp(0),d=1/2+phase(1,8)' -verify-diagnostics
// RUN: not marble-opt %s --marble-obligations='compile=true data=true consts=c=n,d=1' 2>&1 | FileCheck %s --check-prefix=NAMED
// NAMED: the value of c is an exact number: an integer, a fraction n/d, an expression of numbers and the number functions (+, -, *, /, ^, sqrt, exp, log, conj, phase, pi, im), or an exact decimal such as 0.3, not n
!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    marble.const @c
    marble.const @d
    // expected-warning@+1 {{(with the values given: the program is checked, and the data reach the convention)}}
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] / (@c - 1)">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * @d">) : !m
    %2 = marble.add %0, %1 : (!m, !m) -> !m
    marble.return %2 : !m
  }
}
