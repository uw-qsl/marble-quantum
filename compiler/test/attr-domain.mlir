// d^(L - 1) is accepted with the domain L >= 1 and rejected without it: a parameter's
// power needs its exponent >= 0 on the domain. A prime's is a Laurent power, 2^(n - 1) on every domain.
// RUN: marble-opt %s --marble-domain="L >= 1" | FileCheck %s
// RUN: not marble-opt %s 2>&1 | FileCheck %s --check-prefix=NODOMAIN
// RUN: not marble-opt %s --marble-domain="n >= " 2>&1 | FileCheck %s --check-prefix=MALFORMED
// RUN: not marble-opt %s --marble-domain="L - 1 >= 0" 2>&1 | FileCheck %s --check-prefix=EXPRESSION

// CHECK: marble.a = #marble.poly<"d^(L - 1)">
// NODOMAIN: error: #marble.poly: cannot decide L - 1 >= 0 on the domain {}
// MALFORMED: marble-opt: --marble-domain: domain constraint 'n >=' is not 'expression >= integer'
// EXPRESSION: marble-opt: --marble-domain: the flag states minima only, `name >= integer`, not L - 1 >= 0
module attributes {marble.a = #marble.poly<"d^(L - 1)">} {}
