// The verifier rejects a negative count, at the operation's location.
// RUN: marble-opt %s -split-input-file -verify-diagnostics

// expected-error@+1 {{'marble.smoke' op count must be nonnegative, got -1}}
marble.smoke -1

// -----

// expected-error@+1 {{'marble.smoke' op count must be nonnegative, got -9223372036854775808}}
marble.smoke -9223372036854775808
