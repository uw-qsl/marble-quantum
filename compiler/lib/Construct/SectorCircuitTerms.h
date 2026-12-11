#pragma once

#include "Construct/BasisCircuitTerms.h"
#include "Construct/CompressionData.h"
#include "Construct/ExactTerms.h"
#include "Construct/FixedMatrixTerms.h"

namespace marble::declaration {

using construct::Window;
// One block of the matrix on its own window of codes.
using Sector = Window;

struct ScalingAmplitude {
  math::XId angle;
  bool negative;
};

enum class SectorLayout : std::uint8_t { prefixWindows, fixedBits };

// What a compression's circuit reads, in the nouns its header writes with (sector_windows).

// One dense block on `core_qubits` qubits of its window and the spare qubit, and the scaling qubit's rotation for it.
struct SectorCore {
  Matrix unitary;
  Formula normalization;
  Formula correction;
  Index core_qubits;
};
// A gate of a frame on a window's active qubits, where the qubits at `controls` hold `values`: an X on the qubit at
// `target`, or the rotation about Y by the one angle of `turn`.
struct FrameStep {
  Index target;
  std::vector<Index> controls;
  std::vector<Index> values;
  std::vector<Formula> turn;
};
// A window's frame on one side: its steps, then its rotations (a found basis on the active qubits).
struct WindowFrame {
  std::vector<FrameStep> steps;
  std::vector<FrameStep> steps_back; // the same steps, the last first: the order a frame is taken back in
  Matrix rotations;
};
// A window whose code qubits from its core's up hold its address.
struct PrefixWindow {
  SectorCore core;
  std::vector<Index> address_bits;
  std::vector<Index> address_values;
};
// A window on its own qubits of the code: the active ones (the core's lowest), the ones fixed to values, and the
// active ones beyond the core's, by position among the active (each 0 on the window's codes).
struct FramedWindow {
  SectorCore core;
  Qubits active;
  std::vector<Index> fixed_bits;
  std::vector<Index> fixed_values;
  std::vector<Index> beyond_core;
  std::vector<Index> zeros;
  WindowFrame right;
  WindowFrame left;
};
// One aligned block of a component's padding codes: its qubits at `bits` hold `values`.
struct PaddingCodes {
  std::vector<Index> bits;
  std::vector<Index> values;
};
struct PaddedComponent {
  Index component;
  std::vector<PaddingCodes> blocks;
};
struct SectorWindows {
  std::vector<PaddedComponent> padded;     // the components with padding codes, where the padding is flagged
  std::vector<ComponentBasis> coordinates; // the change of coordinates, a found basis for each component
  Matrix right;                            // the frame on the code, the columns' side
  Matrix left;                             // and the rows' side
  Formula rest;                            // the scaling qubit's rotation for the rest of the matrix
  std::vector<Formula> sign;               // pi where the rest's scalar is negative, else nothing
  Index window_flags;                      // 1 where a window is flagged by a qubit, else 0
  Index other_flags;                       // 1 where a window flags its active qubits beyond its core, else 0
  std::vector<PrefixWindow> prefix;
  std::vector<FramedWindow> framed;
};
// The sectors selection solved, read for the circuit; none (a reported fault) where a padding has no blocks to read.
[[nodiscard]] std::optional<SectorWindows>
sector_windows(const EntryRegisters &registers, Qubits code, const std::vector<math::Integer> &extents, unsigned width,
               const BasisTurns &coordinates, llvm::ArrayRef<BasisTurn> left, llvm::ArrayRef<BasisTurn> right,
               ScalingAmplitude remaining, SectorLayout layout, bool padding, llvm::ArrayRef<Sector> sectors);

} // namespace marble::declaration
