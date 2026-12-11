#pragma once

#include <memory>
#include <string_view>
#include <variant>
#include <vector>

#include <map>

#include "Construct/Diagonal.h"
#include "Construct/PhaseForms.h"
#include "Construct/RegisterPlanTerms.h"
#include "Construct/Registers.h"
#include "marble/Support/Check.h"

namespace marble::declaration {

// The coefficients of a polynomial with respect to one coordinate or its tuple components.
struct CoordinatePolynomial {
  using Powers = std::vector<std::uint32_t>;
  std::map<Powers, math::PolyId> coefficients;
  math::Integer commonDenominator{1};

  [[nodiscard]] std::uint32_t degree() const;
};

// A signed product of shifted coordinates, e.g. -(x + 1) * (x + 2), plus its closed part.
struct ShiftedFactors {
  std::vector<math::XId> offsets;
  math::XId atZero;
  std::size_t zeroOffsets;
  bool negative;
};

// Coefficients of a phase numerator read on the data bits. The constant part is kept
// separately for the global phase; e.g. phase(3 * x * x + 1, 8) has constant part 1.
struct BitPhaseCoefficients {
  struct Monomial {
    std::vector<std::uint32_t> powers;
    math::XId coefficient;
    friend bool operator==(const Monomial &, const Monomial &) = default;
  };
  struct ShiftedProduct {
    std::vector<math::XId> offsets;
    std::size_t zeroOffsets;
    bool negative;
    friend bool operator==(const ShiftedProduct &, const ShiftedProduct &) = default;
  };
  std::vector<math::XId> widths;
  math::XId modulus;
  std::variant<std::vector<Monomial>, ShiftedProduct> numerator;
  std::uint32_t degree;
  math::XId atZero;
  friend bool operator==(const BitPhaseCoefficients &, const BitPhaseCoefficients &) = default;
};

} // namespace marble::declaration

namespace marble::construct {

using marble::declaration::BitPhaseCoefficients;
using marble::declaration::CoordinatePolynomial;
using marble::declaration::ShiftedFactors;

mlir::FailureOr<std::optional<CoordinatePolynomial>> readCoordinatePolynomial(normalize::Queries &queries,
                                                                              math::PolyId polynomial,
                                                                              std::string_view coordinate,
                                                                              std::size_t components);
mlir::FailureOr<BitPhaseCoefficients> phasesOfPolynomial(MatchContext &match, llvm::ArrayRef<math::PolyId> extents,
                                                         math::PolyId modulus, const CoordinatePolynomial &polynomial);
BitPhaseCoefficients phasesOfPolynomial(MatchContext &match, llvm::ArrayRef<math::PolyId> extents, math::PolyId modulus,
                                        const ShiftedFactors &polynomial);

// The encoding of a numerator's coefficients that the terms' lemma and writer read: the number of components, their
// widths, the modulus, then each monomial's exponents and coefficient (or a signed product's offsets).
std::vector<math::XId> bitPhaseArguments(math::ExactExprs &exact, const BitPhaseCoefficients &coefficients);

// The gates of the terms of the polynomial the arguments encode, by class and number of controls (exact where its
// terms are walked at the size, a bound where a register is too wide to walk), and the claim.
struct BitMonomialGates {
  std::vector<select::GateGroup> groups;
  select::CountClaim claim = select::ExactCount{};
};
mlir::FailureOr<BitMonomialGates> priceBitMonomials(math::ExactExprs &exact, const normalize::Queries &queries,
                                                    llvm::ArrayRef<math::XId> arguments);
// Writes the terms at the target: each nonempty set of the register's bits whose coefficient is not 0 modulo the
// modulus, in `forEachPhaseTerm`'s order, on `input` (the components' qubits in order), as one phase on its last bit
// controlled by the others.
mlir::LogicalResult writeBitMonomialPhases(LowerContext &lower, llvm::ArrayRef<math::XId> arguments,
                                           llvm::ArrayRef<circuit::Qubit> input);

} // namespace marble::construct

namespace marble::declaration {

// The encoding of a polynomial's bit phase coefficients that bit_monomials reads (the terms' lemma and writer).
[[nodiscard]] std::vector<math::XId> bit_phase_arguments(math::ExactExprs &exact,
                                                         const BitPhaseCoefficients &coefficients);

} // namespace marble::declaration
