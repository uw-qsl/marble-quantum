// marble.smoke prints, parses and prints again to the same text.
// RUN: marble-opt %s | marble-opt | FileCheck %s

// CHECK-LABEL: module
// CHECK: marble.smoke 0
// CHECK-NEXT: marble.smoke 3
// CHECK-NEXT: marble.smoke 9223372036854775807
marble.smoke 0
marble.smoke 3
marble.smoke 9223372036854775807
