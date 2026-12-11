#pragma once

// Names the registers of a circuit's OpenQASM file before any gate is written: the data input, the allocations in
// order, and one register for every temporary qubit (of temporary registers and of each multiply controlled gate's
// AND ladder), whose qubits any later temporary reuses once freed, so it is only as wide as the most live at once.

#include <string>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "marble/Dialect/Circuit/CircuitOps.h"

namespace marble::circuit::qasm {

struct Names {
  llvm::DenseMap<mlir::Value, std::vector<std::string>> of; // each register's qubits, by bit
  std::vector<std::pair<std::string, unsigned>> declared;   // in declaration order
  std::vector<std::string> input;                           // the data input's qubits, lowest bit first
  std::vector<std::string> output;                          // the data output's qubits, lowest bit first
  std::vector<std::string> postselected;                    // qubit by qubit, in declaration order
  bool measures = false;
  // The temporaries each multiply controlled gate's AND ladder is written on, by gate: as many as the count says it
  // holds at once.
  llvm::DenseMap<mlir::Operation *, std::vector<std::string>> ladders;
};

Names nameRegisters(CircuitOp circuit);

} // namespace marble::circuit::qasm
