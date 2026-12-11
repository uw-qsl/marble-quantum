#pragma once

#include "Construct/ExactTerms.h"
#include "Construct/RegisterConstructionTerms.h"
#include "marble/math/Circulant.h"

namespace marble::declaration {

using Stencil = math::Stencil;
using RegisterWidth = math::XId;

// c times phase(a * row * column, N) on one coordinate per side.
[[nodiscard]] constexpr EntryPattern scaled_bilinear_phase() { return EntryPattern::bilinearPhase; }

// Exact form of a restricted bilinear phase, with the wider extent as its modulus.
struct BilinearPhase {
  EntryFactors coefficientFactors;
  RegisterExtent modulus;
  std::optional<RegisterExtent> restriction;
  ClosedInteger twist;
  bool restrictRows;
};

struct FactoredTwist {
  std::uint64_t halvings;
  ClosedInteger odd;
};

[[nodiscard]] std::optional<BilinearPhase> bilinear_phase(const EntryRegisters &registers);
[[nodiscard]] std::optional<RegisterWidth> power_of_two_exponent(const EntryRegisters &registers,
                                                                 RegisterExtent extent);
[[nodiscard]] FactoredTwist factor_out_twos(const ClosedInteger &twist);
[[nodiscard]] bool is_unit_modulo(const EntryRegisters &registers, const ClosedInteger &twist, RegisterExtent modulus);
[[nodiscard]] std::optional<ExactNumber> closed_product(const EntryRegisters &registers, const EntryFactors &factors);

// The nouns a cyclic transform's circuit is written from (CharactersOverZn.h, FourierOverZn.h): the transform's
// qubits, the modulus and the twist, the narrower side's range, and the qubits the transform's output is exchanged
// onto the rows from. `narrowedColumns` / `narrowedRows` hold the one range of the side that is narrower than the
// modulus, or none.
struct CyclicPieces {
  Formula coefficient;
  Index modulus;
  Index twist;
  Index commonTwos;
  Qubits wide;
  Qubits moveFrom;
  Qubits moveOnto;
  std::vector<Range> narrowedColumns;
  std::vector<Range> narrowedRows;
};
// The pieces of a read bilinear phase with its twist split and its coefficient: where the wider side is the rows' or
// the columns' by which side is narrower (the columns' transform acts on the rows' qubits).
[[nodiscard]] CyclicPieces cyclic_pieces(const EntryRegisters &registers, const BilinearPhase &entry,
                                         const FactoredTwist &twist, const ExactNumber &coefficient,
                                         std::optional<RegisterWidth> exponent);

// The signal-processing route of a circulant stencil: its supremum, its lowest power of the shift and the L + 1
// rotations of the ancilla (SymbolConstruction.h writes them).
struct StencilSignal {
  // The circulant acts on Range 2^width.
  Index width;
  Index modulus;
  Formula supremum;
  // The rotations of the ancilla: the first, then one after each layer of the signal.
  Formula firstAngle;
  std::vector<Formula> laterAngles;
  // The symbol's lowest power of the shift, or none where it is 0.
  std::vector<Index> lowestPower;
};
[[nodiscard]] std::optional<StencilSignal> polynomial_signal(const EntryRegisters &registers, const Stencil &stencil,
                                                             RegisterWidth width);

} // namespace marble::declaration
