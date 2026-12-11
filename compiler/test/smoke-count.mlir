// --marble-test-count-smoke emits one remark with the number of marble.smoke operations.
// RUN: marble-opt %s --marble-test-count-smoke -verify-diagnostics -split-input-file

// expected-remark@+1 {{marble.smoke operations: 3}}
module {
  marble.smoke 1
  marble.smoke 2
  func.func @f() {
    marble.smoke 3
    return
  }
}

// -----

// expected-remark@+1 {{marble.smoke operations: 0}}
module {
}
