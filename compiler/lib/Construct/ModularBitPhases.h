#pragma once

#include "Construct/Registers.h"

namespace marble::construct {

// The exponent e of a modulus 2^e, read by the modulus' form (a number, or a size with a power of two form), so that
// no number of e bits is built; none where the modulus is not of that form.
std::optional<math::XId> powerOfTwoExponentOf(math::ExactExprs &exact, const normalize::Queries &queries,
                                              math::XId modulus);

// The gates of the phases turned by 2 pi (slope 2^i mod M) / M on the bits i in [first, first + count), by class
// (the lemma of ModularBitPhases.cpp: M' = M / gcd, t = trailing zeros, [K > 1]), exact at any size. This is the
// summation lemma of a repeat over bits whose phase is fraction_of_turn(slope * 2^k, modulus).
mlir::FailureOr<std::vector<select::GateGroup>> binaryWeightPhaseGroups(math::ExactExprs &exact,
                                                                        normalize::Queries &queries, math::XId slope,
                                                                        math::XId modulus, math::XId first,
                                                                        math::XId count);

// Whether the residue of the slope modulo the modulus is not read at the names (past the bits budget, or a found
// value): the price of the phases is then unknown, with no exclusion. None for a modulus of the form 2^e (given by its
// exponent), whose phases are read by the 2-adic form of the slope.
std::optional<MissingPrice> missingBinaryWeightPrice(math::ExactExprs &exact, const math::Names &names, math::XId slope,
                                                     math::XId modulus, std::optional<math::XId> powerOfTwoExponent);

// The phase of bit number `bitIndex` (the qubit `bit`): 2 pi (slope 2^bitIndex mod M) / M, none where a whole turn.
// A modulus of the form 2^e is read by the 2-adic form of the slope; any other by residues.
mlir::LogicalResult writeBinaryWeightPhase(LowerContext &lower, math::XId slope, math::XId modulus,
                                           std::uint64_t bitIndex, circuit::Qubit bit);

} // namespace marble::construct
