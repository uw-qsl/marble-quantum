#include "Construct/DiagonalEntryTerms.h"

#include "marble/Support/Check.h"

namespace marble::declaration {

std::optional<AffinePhaseTerms> affine_phase_terms(const EntryRegisters &registers) {
  return read_diagonal_entry_as<AffinePhaseTerms>(
      registers, [&](const DiagonalEntry &entry) -> mlir::FailureOr<std::optional<AffinePhaseTerms>> {
        MARBLE_CHECK(extents, entry.extents());
        const auto factors = entry.varying_factors();
        if (entry.reads_family_indices() || extents->size() != 1 || factors.size() != 1)
          return std::optional<AffinePhaseTerms>{};
        MARBLE_CHECK(phase, entry.phase_fraction(factors.front()));
        if (!*phase)
          return std::optional<AffinePhaseTerms>{};
        const auto &[numerator, denominator] = **phase;
        MARBLE_CHECK(modulusAxes, entry.coordinates_of(denominator));
        MARBLE_CHECK(scope, entry.coordinate_scope());
        if (!modulusAxes->empty())
          return std::optional<AffinePhaseTerms>{};
        MARBLE_CHECK(modulus, entry.canonical_number(denominator));
        MARBLE_CHECK(exponentAxes, entry.coordinates_of(numerator));
        if (exponentAxes->size() != 1 || !exponentAxes->front().path.empty())
          return std::optional<AffinePhaseTerms>{};
        MARBLE_CHECK(nonlinear, entry.has_nonlinear_coordinate(numerator, *scope));
        if (*nonlinear)
          return std::optional<AffinePhaseTerms>{};
        MARBLE_CHECK(exponent, entry.canonical_number(numerator, *scope));
        MARBLE_CHECK(affine, entry.affine_coefficients(*exponent, exponentAxes->front().name));
        if (!*affine)
          return std::optional<AffinePhaseTerms>{};
        MARBLE_CHECK(closedFactor, entry.closed_coefficient());

        auto &exact = entry.exact();
        return std::optional(AffinePhaseTerms{.scale = exact_number(registers, exact.scalar(*closedFactor)),
                                              .slope = exact_number(registers, exact.size((**affine).slope)),
                                              .offset = exact_number(registers, exact.size((**affine).offset)),
                                              .modulus = exact_number(registers, exact.size(*modulus))});
      });
}

std::optional<ComparatorTerms> comparator_terms(const EntryRegisters &registers) {
  return read_diagonal_entry_as<ComparatorTerms>(
      registers, [&](const DiagonalEntry &entry) -> mlir::FailureOr<std::optional<ComparatorTerms>> {
        MARBLE_CHECK(extents, entry.extents());
        const auto weights = entry.varying_factors();
        if (entry.reads_family_indices() || extents->size() != 1 || weights.size() != 1)
          return std::optional<ComparatorTerms>{};
        MARBLE_CHECK(affine, entry.affine_in(weights.front(), entry.factor_coordinates(0)));
        if (!*affine)
          return std::optional<ComparatorTerms>{};
        const auto shift = entry.power_of_two_exponent((**affine).slope);
        if (!shift)
          return std::optional<ComparatorTerms>{};
        const auto extent = extents->front();
        MARBLE_CHECK(maximum, entry.affine_at_last(**affine, extent));
        MARBLE_CHECK(maximumMinusOne, entry.minus_integer(*maximum, 1));
        MARBLE_CHECK(startsAtOrAboveZero, entry.nonnegative((**affine).offset));
        MARBLE_CHECK(reachesOne, entry.nonnegative(*maximumMinusOne));
        MARBLE_CHECK(scalar, entry.closed_coefficient());
        if (!*startsAtOrAboveZero || !*reachesOne)
          return std::optional<ComparatorTerms>{};

        auto &exact = entry.exact();
        return std::optional(ComparatorTerms{.shift = exact_index(registers, *shift),
                                             .offset = exact_index(registers, exact.size((**affine).offset)),
                                             .samples = exact_index(registers, exact.size(*maximum)),
                                             .coefficient = exact_number(registers, exact.scalar(*scalar))});
      });
}

std::optional<PolynomialPhaseTerms> polynomial_phase_terms(const EntryRegisters &registers) {
  return read_diagonal_entry_as<PolynomialPhaseTerms>(
      registers, [&](const DiagonalEntry &entry) -> mlir::FailureOr<std::optional<PolynomialPhaseTerms>> {
        MARBLE_CHECK(extents, entry.extents());
        MARBLE_CHECK(scope, entry.coordinate_scope());
        const auto factors = entry.varying_factors();
        if (entry.reads_family_indices() || factors.size() != 1)
          return std::optional<PolynomialPhaseTerms>{};
        MARBLE_CHECK(phase, entry.phase_fraction(factors.front()));
        if (!*phase)
          return std::optional<PolynomialPhaseTerms>{};
        const auto &[numerator, denominator] = **phase;
        MARBLE_CHECK(modulusAxes, entry.coordinates_of(denominator));
        MARBLE_CHECK(exponentAxes, entry.coordinates_of(numerator));
        if (!modulusAxes->empty() || exponentAxes->empty())
          return std::optional<PolynomialPhaseTerms>{};

        std::optional<ShiftedFactors> factored;
        if (extents->size() == 1 && exponentAxes->size() == 1) {
          MARBLE_CHECK(parts, entry.shifted_factors(numerator, exponentAxes->front()));
          factored = *std::move(parts);
        }
        MARBLE_CHECK(modulus, entry.canonical_number(denominator));
        std::optional<BitPhaseCoefficients> bits;
        if (factored) {
          bits = entry.bit_phase_coefficients(*extents, *modulus, *factored);
        } else {
          MARBLE_CHECK(exponent, entry.canonical_number(numerator, *scope));
          MARBLE_CHECK(polynomial,
                       entry.polynomial_coefficients(*exponent, exponentAxes->front().name, extents->size()));
          if (!*polynomial || (**polynomial).degree() < 2)
            return std::optional<PolynomialPhaseTerms>{};
          MARBLE_CHECK(phases, entry.bit_phase_coefficients(*extents, *modulus, **polynomial));
          bits = *std::move(phases);
        }
        MARBLE_CHECK(closedFactor, entry.closed_coefficient());
        auto &exact = entry.exact();
        std::vector<Formula> polynomial;
        for (const auto argument : bit_phase_arguments(exact, *bits))
          polynomial.push_back(exact_number(registers, argument));
        return std::optional(PolynomialPhaseTerms{.scale = exact_number(registers, exact.scalar(*closedFactor)),
                                                  .modulus = exact_number(registers, exact.size(*modulus)),
                                                  .constant_term = exact_number(registers, bits->atZero),
                                                  .polynomial = std::move(polynomial)});
      });
}

} // namespace marble::declaration
