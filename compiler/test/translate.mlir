// marble-translate is MLIR's translation driver with one translation, --circuit-to-qasm:
// it runs, says what it is, lists that translation, and refuses an unknown option cleanly, with a status.
// RUN: marble-translate --help | FileCheck %s --check-prefix=HELP
// RUN: not marble-translate %s --marble-to-openqasm 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not marble-translate %s --mlir-to-llvmir 2>&1 | FileCheck %s --check-prefix=NOT-HERE

// HELP: OVERVIEW: MARBLE translation driver
// HELP: USAGE: marble-translate [options] <input file>
// HELP: Translations to perform
// HELP-NEXT: --circuit-to-qasm
// HELP: --split-input-file
// HELP-NOT: --mlir-to-llvmir
// UNKNOWN: marble-translate: Unknown command line argument '--marble-to-openqasm'
// NOT-HERE: marble-translate: Unknown command line argument '--mlir-to-llvmir'
module {
}
// the translation of a module with no circuit is the empty program
// RUN: marble-translate %s --circuit-to-qasm | count 0
