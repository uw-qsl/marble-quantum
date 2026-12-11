#include "Construct/DiagonalEntry.h"

#include <algorithm>

#include "Construct/Magnitude.h"
#include "Construct/PhaseForms.h"
#include "marble/math/Canonical.h"
#include "marble/math/Interval.h"

namespace marble::declaration {

ShapeType DiagonalEntry::shape() const { return entry_.type.getRows(); }
bool DiagonalEntry::matches() const { return weight_.has_value(); }
bool DiagonalEntry::reads_family_indices() const { return weight_ && weight_->readsFamilies; }
llvm::ArrayRef<math::ExprId> DiagonalEntry::varying_factors() const {
  return weight_ ? llvm::ArrayRef(weight_->reading) : llvm::ArrayRef<math::ExprId>{};
}
llvm::ArrayRef<math::Axis> DiagonalEntry::factor_coordinates(std::size_t factor) const {
  return weight_ && factor < weight_->axes.size() ? llvm::ArrayRef(weight_->axes[factor])
                                                  : llvm::ArrayRef<math::Axis>{};
}
mlir::FailureOr<std::vector<math::PolyId>> DiagonalEntry::extents() const { return match_.queries.extents(shape()); }
mlir::FailureOr<std::reference_wrapper<const math::Scope>> DiagonalEntry::coordinate_scope() const {
  return match_.queries.scopeOf(entry_, environment_);
}
mlir::FailureOr<std::vector<math::Axis>> DiagonalEntry::coordinates_of(math::ExprId expression) const {
  return match_.queries.reads(entry_, environment_, expression);
}
mlir::FailureOr<math::ExprId> DiagonalEntry::closed_coefficient() const {
  if (!weight_)
    return mlir::failure();
  return match_.build.product(weight_->constants);
}
mlir::FailureOr<math::ExprId> DiagonalEntry::varying_product() const {
  return weight_ ? match_.build.product(weight_->reading) : mlir::FailureOr<math::ExprId>(mlir::failure());
}
mlir::FailureOr<std::optional<PhaseFraction>> DiagonalEntry::phase_fraction(math::ExprId expression) const {
  MARBLE_CHECK(phase, normalize::integerPhaseOf(match_.build, entry_, environment_, expression));
  if (!*phase)
    return std::optional<PhaseFraction>{};
  return std::optional(PhaseFraction{.numerator = (**phase).e, .modulus = (**phase).m});
}
mlir::FailureOr<math::PolyId> DiagonalEntry::canonical_number(math::ExprId expression) const {
  auto &queries = match_.queries;
  return queries.answered(math::canonical(queries.context(), queries.formulas(), expression));
}
mlir::FailureOr<math::PolyId> DiagonalEntry::canonical_number(math::ExprId expression, const math::Scope &scope) const {
  auto &queries = match_.queries;
  return queries.answered(math::canonical(queries.context(), queries.formulas(), expression, scope));
}
mlir::FailureOr<bool> DiagonalEntry::has_nonlinear_coordinate(math::ExprId expression, const math::Scope &scope) const {
  auto &queries = match_.queries;
  return queries.answered(math::proves_nonlinear_index(queries.context(), queries.formulas(), expression, scope));
}
mlir::FailureOr<std::optional<AffineCoefficients>>
DiagonalEntry::affine_coefficients(math::PolyId expression, std::string_view coordinate) const {
  auto &queries = match_.queries;
  auto &context = queries.context();
  MARBLE_CHECK(symbol, queries.answered(context.var(coordinate)));
  MARBLE_CHECK(parts, queries.answered(construct::linear(context, expression, *symbol)));
  if (!*parts)
    return std::optional<AffineCoefficients>{};
  return std::optional(AffineCoefficients{.slope = (**parts).a, .offset = (**parts).b});
}
mlir::FailureOr<std::optional<AffineCoefficients>> DiagonalEntry::affine_in(math::ExprId expression,
                                                                            llvm::ArrayRef<math::Axis> axes) const {
  auto &queries = match_.queries;
  if (!math::integral(queries.formulas(), expression) || axes.size() != 1 || !axes.front().path.empty())
    return std::optional<AffineCoefficients>{};
  MARBLE_CHECK(polynomial, queries.canonicalIn(entry_, environment_, expression));
  return affine_coefficients(*polynomial, axes.front().name);
}

mlir::FailureOr<math::PolyId> DiagonalEntry::affine_at_last(AffineCoefficients affine, math::PolyId extent) const {
  auto &queries = match_.queries;
  auto &context = queries.context();
  MARBLE_CHECK(last, minus_integer(extent, 1));
  MARBLE_CHECK(scaled, queries.answered(context.mul(affine.slope, *last)));
  return queries.answered(context.add(*scaled, affine.offset));
}

mlir::FailureOr<math::PolyId> DiagonalEntry::minus_integer(math::PolyId value, std::int64_t amount) const {
  auto &queries = match_.queries;
  auto &context = queries.context();
  return queries.answered(context.sub(value, context.constant(math::Rational(amount))));
}

mlir::FailureOr<bool> DiagonalEntry::nonnegative(math::PolyId value) const {
  return match_.queries.decidedNonnegative(entry_, environment_, value);
}

mlir::FailureOr<std::optional<ShiftedFactors>> DiagonalEntry::shifted_factors(math::ExprId expression,
                                                                              const math::Axis &coordinate) const {
  MARBLE_CHECK(factors, construct::factoredPhaseExponent(match_, expression, coordinate));
  if (!*factors)
    return std::optional<ShiftedFactors>{};
  auto &data = **factors;
  return std::optional(ShiftedFactors{.offsets = std::move(data.offsets),
                                      .atZero = data.atZero,
                                      .zeroOffsets = data.zeroOffsets,
                                      .negative = data.negative});
}
mlir::FailureOr<std::optional<CoordinatePolynomial>>
DiagonalEntry::polynomial_coefficients(math::PolyId expression, std::string_view coordinate,
                                       std::size_t components) const {
  return construct::readCoordinatePolynomial(match_.queries, expression, coordinate, components);
}
mlir::FailureOr<BitPhaseCoefficients> DiagonalEntry::bit_phase_coefficients(llvm::ArrayRef<math::PolyId> extents,
                                                                            math::PolyId modulus,
                                                                            const CoordinatePolynomial &value) const {
  return construct::phasesOfPolynomial(match_, extents, modulus, value);
}
BitPhaseCoefficients DiagonalEntry::bit_phase_coefficients(llvm::ArrayRef<math::PolyId> extents, math::PolyId modulus,
                                                           const ShiftedFactors &value) const {
  return construct::phasesOfPolynomial(match_, extents, modulus, value);
}
std::optional<math::XId> DiagonalEntry::power_of_two_exponent(math::PolyId number) const {
  return construct::powerOf2(exact(), match_.queries.context(), number);
}
std::optional<ExponentialForm> DiagonalEntry::exponential_form(math::ExprId expression) const {
  const auto &power = math::node(match_.queries.formulas(), expression);
  if (power.op == math::FormulaOp::exp)
    return ExponentialForm{.exponent = power.args.front()};
  if (power.op == math::FormulaOp::pow && power.args.size() == 2)
    return ExponentialForm{.base = power.args.front(), .exponent = power.args.back()};
  return {};
}
mlir::FailureOr<bool> DiagonalEntry::is_closed_real(math::ExprId expression) const {
  return construct::closedReal(match_, entry_, environment_, expression);
}
bool DiagonalEntry::is_coordinate(math::ExprId expression, std::string_view coordinate) const {
  const auto &value = math::node(match_.queries.formulas(), expression);
  return value.op == math::FormulaOp::variable && value.name == coordinate && value.path.empty() && value.bound == 0;
}
mlir::FailureOr<std::optional<math::ExprId>> DiagonalEntry::zero_offset_coefficient(math::ExprId expression,
                                                                                    std::string_view coordinate) const {
  MARBLE_CHECK(scope, coordinate_scope());
  MARBLE_CHECK(polynomial, canonical_number(expression, *scope));
  MARBLE_CHECK(parts, affine_coefficients(*polynomial, coordinate));
  auto &queries = match_.queries;
  const auto &context = queries.context();
  if (!*parts || context.constant_value((**parts).offset) != math::Rational(0))
    return std::optional<math::ExprId>{};
  MARBLE_CHECK(coefficient, queries.answered(math::formula_of(context, queries.formulas(), (**parts).slope,
                                                              queries.dialect().getBudget())));
  const math::ExprId slope = *coefficient;
  return std::optional(slope);
}
bool DiagonalEntry::is_integer(math::ExprId expression) const {
  const auto &formulas = match_.queries.formulas();
  const auto &value = math::node(formulas, expression);
  const bool literal = value.op == math::FormulaOp::integer || value.op == math::FormulaOp::rational;
  return (literal && value.number.is_integer()) || math::sort(formulas, expression) == math::Sort::index;
}
math::XId DiagonalEntry::exact_scalar(math::ExprId expression) const {
  const auto &value = math::node(match_.queries.formulas(), expression);
  const bool literal = value.op == math::FormulaOp::integer || value.op == math::FormulaOp::rational;
  return literal ? exact().number(value.number) : exact().scalar(expression);
}

math::ExactExprs &DiagonalEntry::exact() const { return match_.exact; }

// A power of 2, or one term, a power of 2 times powers of the prime 2.
bool DiagonalEntry::fills_binary_register(math::PolyId extent) const {
  const auto &ctx = match_.queries.context();
  const auto terms = ctx.terms(extent);
  if (terms.size() != 1) {
    return false;
  }
  const math::Rational &c = terms.front().coefficient;
  const math::Integer top = c.numerator();
  if (c.denominator() != math::Integer(1) || top.sign() <= 0 || top != math::power2(math::trailing_zeros(top))) {
    return false;
  }
  return std::ranges::all_of(ctx.factors(terms.front().monomial), [&](const math::Factor &f) {
    const math::Symbol &s = ctx.data(f.symbol);
    return s.kind == math::SymbolKind::power && s.name.empty() && s.prime == math::Integer(2);
  });
}

} // namespace marble::declaration
