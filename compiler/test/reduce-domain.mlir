// marble-reduce --marble-domain (tools/common/DomainFlag.h): a module attribute outside a program, whose power needs a
// domain, parses with one and is refused without, as in marble-opt (attr-domain.mlir). Every candidate is interesting
// (the test, /usr/bin/false, exits 1), so the reducer keeps the smallest module, the attribute included.
// RUN: not marble-reduce %s -o %t.none --reduction-tree="test=/usr/bin/false" 2>&1 | FileCheck %s --check-prefix=NODOMAIN
// RUN: marble-reduce %s --marble-domain="L >= 1" -o %t.with --reduction-tree="test=/usr/bin/false"
// RUN: FileCheck %s < %t.with
// RUN: marble-reduce %s --marble-domain "L >= 1" -o %t.spaced --reduction-tree="test=/usr/bin/false"
// RUN: FileCheck %s < %t.spaced
// RUN: not marble-reduce %s --marble-domain="L >= " --reduction-tree="test=/usr/bin/false" 2>&1 | FileCheck %s --check-prefix=MALFORMED

// NODOMAIN: cannot decide L - 1 >= 0 on the domain {}
// CHECK: marble.a = #marble.poly<"d^(L - 1)">
// MALFORMED: marble-reduce: --marble-domain: domain constraint 'L >=' is not 'expression >= integer'
module attributes {marble.a = #marble.poly<"d^(L - 1)">} {}
