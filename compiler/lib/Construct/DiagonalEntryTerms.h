#pragma once

// The family readers of the diagonal constructions that read one phase or one comparison of the row: each reads the
// diagonal's entry (DiagonalEntry.h) and returns the nouns its header's Prepared holds, or none where the entry is
// not of its form.

#include "Construct/DiagonalEntry.h"

namespace marble::declaration {

// A closed coefficient times phase(slope * row + offset, modulus): its scale, slope, offset and modulus.
struct AffinePhaseTerms {
  Formula scale;
  Formula slope;
  Formula offset;
  Formula modulus;
};
[[nodiscard]] std::optional<AffinePhaseTerms> affine_phase_terms(const EntryRegisters &registers);

// The kept fraction of M in [0, A) below g(row) = 2^shift * row + offset, with A = g(last row) samples.
struct ComparatorTerms {
  Index shift;
  Index offset;
  Index samples;
  Formula coefficient;
};
[[nodiscard]] std::optional<ComparatorTerms> comparator_terms(const EntryRegisters &registers);

// A closed coefficient times phase(P(row), modulus) with P of degree at least two: the modulus, the numerator at row 0,
// and the numerator's coefficients on the register's bits.
struct PolynomialPhaseTerms {
  Formula scale;
  Formula modulus;
  Formula constant_term;
  std::vector<Formula> polynomial;
};
[[nodiscard]] std::optional<PolynomialPhaseTerms> polynomial_phase_terms(const EntryRegisters &registers);

} // namespace marble::declaration
