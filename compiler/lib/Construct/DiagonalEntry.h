#pragma once

#include "Construct/BitProductPhases.h"
#include "Construct/SignProducts.h"

namespace marble::declaration {

// The numerator and modulus of a phase, e.g. phase(3 * row + 1, 8).
struct PhaseFraction {
  math::ExprId numerator;
  math::ExprId modulus;
};

// A power with an explicit base, or exp(exponent) with Euler's number as its base.
struct ExponentialForm {
  std::optional<math::ExprId> base;
  math::ExprId exponent;
};

// The coefficients of slope * coordinate + offset.
struct AffineCoefficients {
  math::PolyId slope;
  math::PolyId offset;
};

template <class Reading, class Read>
[[nodiscard]] std::optional<Reading> read_diagonal_entry_as(const EntryRegisters &registers, Read &&read,
                                                            source_location source = source_location::current());

// The exact entry of a diagonal, with closed and coordinate-dependent factors read once.
class DiagonalEntry {
public:
  [[nodiscard]] ShapeType shape() const;
  [[nodiscard]] bool matches() const;
  [[nodiscard]] bool reads_family_indices() const;
  [[nodiscard]] llvm::ArrayRef<math::ExprId> varying_factors() const;
  [[nodiscard]] llvm::ArrayRef<math::Axis> factor_coordinates(std::size_t factor) const;
  [[nodiscard]] mlir::FailureOr<std::vector<math::PolyId>> extents() const;
  // Whether the extent is 2^w by its form, so that x = 2^w - 1 (every bit 1) is a row.
  [[nodiscard]] bool fills_binary_register(math::PolyId extent) const;
  [[nodiscard]] mlir::FailureOr<std::reference_wrapper<const math::Scope>> coordinate_scope() const;
  [[nodiscard]] mlir::FailureOr<std::vector<math::Axis>> coordinates_of(math::ExprId expression) const;
  [[nodiscard]] mlir::FailureOr<math::ExprId> closed_coefficient() const;
  [[nodiscard]] mlir::FailureOr<math::ExprId> varying_product() const;
  [[nodiscard]] mlir::FailureOr<std::optional<PhaseFraction>> phase_fraction(math::ExprId expression) const;
  [[nodiscard]] mlir::FailureOr<math::PolyId> canonical_number(math::ExprId expression) const;
  [[nodiscard]] mlir::FailureOr<math::PolyId> canonical_number(math::ExprId expression, const math::Scope &scope) const;
  [[nodiscard]] mlir::FailureOr<bool> has_nonlinear_coordinate(math::ExprId expression, const math::Scope &scope) const;
  [[nodiscard]] mlir::FailureOr<std::optional<AffineCoefficients>>
  affine_coefficients(math::PolyId expression, std::string_view coordinate) const;
  [[nodiscard]] mlir::FailureOr<std::optional<AffineCoefficients>> affine_in(math::ExprId expression,
                                                                             llvm::ArrayRef<math::Axis> axes) const;
  [[nodiscard]] mlir::FailureOr<math::PolyId> affine_at_last(AffineCoefficients affine, math::PolyId extent) const;
  [[nodiscard]] mlir::FailureOr<math::PolyId> minus_integer(math::PolyId value, std::int64_t amount) const;
  [[nodiscard]] mlir::FailureOr<bool> nonnegative(math::PolyId value) const;
  [[nodiscard]] mlir::FailureOr<std::optional<ShiftedFactors>> shifted_factors(math::ExprId expression,
                                                                               const math::Axis &coordinate) const;
  [[nodiscard]] mlir::FailureOr<std::optional<CoordinatePolynomial>>
  polynomial_coefficients(math::PolyId expression, std::string_view coordinate, std::size_t components) const;
  [[nodiscard]] mlir::FailureOr<BitPhaseCoefficients> bit_phase_coefficients(llvm::ArrayRef<math::PolyId> extents,
                                                                             math::PolyId modulus,
                                                                             const CoordinatePolynomial &value) const;
  [[nodiscard]] BitPhaseCoefficients bit_phase_coefficients(llvm::ArrayRef<math::PolyId> extents, math::PolyId modulus,
                                                            const ShiftedFactors &value) const;
  [[nodiscard]] std::optional<math::XId> power_of_two_exponent(math::PolyId number) const;
  [[nodiscard]] std::optional<ExponentialForm> exponential_form(math::ExprId expression) const;
  [[nodiscard]] mlir::FailureOr<bool> is_closed_real(math::ExprId expression) const;
  [[nodiscard]] bool is_coordinate(math::ExprId expression, std::string_view coordinate) const;
  [[nodiscard]] mlir::FailureOr<std::optional<math::ExprId>> zero_offset_coefficient(math::ExprId expression,
                                                                                     std::string_view coordinate) const;
  [[nodiscard]] bool is_integer(math::ExprId expression) const;
  [[nodiscard]] math::XId exact_scalar(math::ExprId expression) const;
  [[nodiscard]] mlir::FailureOr<std::vector<std::vector<SignProduct>>> sign_product_groupings(math::ExprId value) const;
  [[nodiscard]] math::ExactExprs &exact() const;

private:
  template <class Reading, class Read>
  friend std::optional<Reading> read_diagonal_entry_as(const EntryRegisters &, Read &&, source_location);

  DiagonalEntry(construct::MatchContext &match, const normalize::Term &entry, const normalize::Env &environment,
                const std::optional<construct::DiagonalWeight> &weight)
      : match_(match), entry_(entry), environment_(environment), weight_(weight) {}

  construct::MatchContext &match_;
  const normalize::Term &entry_;
  const normalize::Env &environment_;
  const std::optional<construct::DiagonalWeight> &weight_;
};

// The reading `read` makes of the diagonal's entry (none where it is not of the form), as the nouns it returns.
template <class Reading, class Read>
std::optional<Reading> read_diagonal_entry_as(const EntryRegisters &registers, Read &&read, source_location source) {
  return detail::readRegisterEntry(
      registers, diagonal_entries(),
      [&](construct::MatchContext &match, const normalize::Term &entry,
          const normalize::Env &environment) -> mlir::FailureOr<std::optional<Reading>> {
        MARBLE_CHECK(weight, construct::diagonalOf(match, entry, environment));
        const DiagonalEntry diagonal(match, entry, environment, *weight);
        auto answer = std::forward<Read>(read)(diagonal);
        if (mlir::succeeded(answer) && *answer && !diagonal.matches()) {
          detail::DeclarationBuild::reportIssue("Accept only a match of diagonal_entries()", source);
          return std::optional<Reading>{};
        }
        return answer;
      },
      source);
}

} // namespace marble::declaration
