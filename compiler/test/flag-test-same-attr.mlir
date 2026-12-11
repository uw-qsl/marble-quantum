// --marble-test-same-attr needs the module attributes marble.a and marble.b, and refuses a module that lacks either
// (the remarks for modules that have both are in attr-same.mlir).
// RUN: marble-opt %s -split-input-file --marble-test-same-attr -verify-diagnostics

// expected-error@+1 {{--marble-test-same-attr needs the module attributes marble.a and marble.b}}
module {
}

// -----

// expected-error@+1 {{--marble-test-same-attr needs the module attributes marble.a and marble.b}}
module attributes {marble.a = "x"} {
}

// -----

// expected-error@+1 {{--marble-test-same-attr needs the module attributes marble.a and marble.b}}
module attributes {marble.b = "x"} {
}
