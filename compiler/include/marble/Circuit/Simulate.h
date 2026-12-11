#pragma once

// The simulator oracle (test-only): a sparse statevector run of a circuit at one target
// size, from which the encoded block is read, B[r][c] = ⟨r on the output, 0 elsewhere| U |c on the input, 0 elsewhere⟩,
// so that α·B is compared with the denotation. It checks the circuit's own contracts as it runs: an AND's target is
// |0⟩ before it, and holds the AND of its controls before its uncompute; a temporary is |0⟩ in every branch when it is
// freed. Angles are taken as doubles (Exact's approx), the only floating point near a circuit.

#include <complex>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/math/Integer.h"

namespace marble::circuit {

struct Block {
  std::uint64_t rows = 0;                    // 2^(the output's width)
  std::uint64_t cols = 0;                    // 2^(the input's width)
  std::vector<std::complex<double>> entries; // row-major
  std::uint64_t writes = 0;                  // the amplitudes the gates wrote, over every column run: its work
  [[nodiscard]] std::complex<double> at(std::uint64_t r, std::uint64_t c) const { return entries[r * cols + c]; }
};

// The block, or what broke: a contract violated, more than kMaxQubits live at once, a data register past 64, or a block
// of more than 2^26 entries (SimulateProgram.h's kMaxBlockEntriesWidth; past it, simulateColumns). With `columns`,
// only those inputs are run, and the other columns are left 0. A sparse state: each gate writes each
// amplitude it holds (a run of gates that only move or phase basis states writes each once, after walking each
// pattern of the qubits it reads once a gate: Simulate.cpp), and a basis state is dropped once it holds 1 on a qubit
// outside the output that no later step changes or frees, which the final ⟨0| there would discard and which no gate
// maps back, so dropping it is exact. A contract a dropped branch would break is not checked there.
std::expected<Block, std::string> simulate(CircuitOp circuit, llvm::ArrayRef<std::uint64_t> columns = {});

// The same run for `columns` only, each column's nonzero entries (row, amplitude) in row order, read off the sparse
// final state, for a block whose rows and columns are too many to hold: no column is ever made a vector of every row.
struct Columns {
  unsigned rowWidth = 0; // the output's qubits: its rows are 2^rowWidth basis states
  unsigned colWidth = 0;
  std::vector<std::vector<std::pair<math::Integer, std::complex<double>>>> nonzeros; // one a column asked for
  std::uint64_t writes = 0;
};
// Each column a basis state of an input of any width (128 qubits and more), its rows the output's, so that a block
// past 64 bits of index is checked where its states stay sparse: with a `support`
// other than 0, a state of more basis states than that ends the column's run with an error (a uniform superposition
// over 2^100 values is not held), after at most one gate's doubling of it.
std::expected<Columns, std::string> simulateColumns(CircuitOp circuit, llvm::ArrayRef<math::Integer> columns,
                                                    std::uint64_t support = 0);

} // namespace marble::circuit
