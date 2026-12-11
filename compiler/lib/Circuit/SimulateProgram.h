#pragma once

// The circuit as the simulator runs it: compiled once for all its columns, with qubit positions resolved, angles
// evaluated and gate matrices numeric, so that no column repeats that work. Not installed.

#include <array>
#include <bitset>
#include <complex>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit::simulation {

using Amplitude = std::complex<double>;
constexpr unsigned kMaxQubits = 512;    // the qubits live at once (a basis state's bits)
constexpr unsigned kMaxBlockWidth = 64; // a data register's qubits: the block's rows and columns index by 64 bits
// The whole block's entries, 2^(w_in + w_out) complex doubles, that simulate() makes: 2^26, 1 GiB;
// past it, a block is simulated by columns
constexpr unsigned kMaxBlockEntriesWidth = 26;
using Key = std::bitset<kMaxQubits>; // a basis state: one bit a qubit, at the qubit's position

enum class StepKind : std::uint8_t { unitary, gphase, swap, andGate, unand, free };

// One operation of the compiled circuit: its positions resolved, its angle evaluated, its matrix numeric; its position
// sets keys of `Bits` bits (Step: kMaxQubits, as the circuit is compiled; a column runs the steps with keys only as
// wide as the circuit's positions, Simulate.cpp).
template <std::size_t Bits> struct StepWithKeys {
  using Kind = StepKind;
  Kind kind = Kind::unitary;
  std::bitset<Bits> controlMask; // the controls' positions
  std::bitset<Bits> controlValue;
  unsigned a = 0; // the target; a swap's first
  unsigned b = 0; // a swap's second
  std::array<Amplitude, 4> m{};
  std::bitset<Bits> freed; // a free's positions
};
using Step = StepWithKeys<kMaxQubits>;

struct Program {
  std::vector<unsigned> input;  // the data input's positions, bit 0 first
  std::vector<unsigned> output; // the output's positions, row bit 0 first
  std::vector<Step> steps;
  unsigned positions = 0; // one more than the highest position a qubit takes: the bits a basis state needs
};

// The circuit's program: an error where a gate's angle has no value or the qubits live at once pass kMaxQubits.
std::expected<Program, std::string> compile(CircuitOp circuit, math::ExactExprs &exact);

} // namespace marble::circuit::simulation
