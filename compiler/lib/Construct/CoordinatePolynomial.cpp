#include "Construct/BitProductPhases.h"

#include <algorithm>
#include <functional>
#include <ranges>

namespace marble::construct {
namespace {

using math::PolyId;
using math::Rational;
using math::XId;

// Whether the symbol s reads the variable `name`, in an operation's arguments too.
bool readsCoordinate(const math::Context &ctx, math::SymbolId s, std::string_view name) {
  llvm::SmallVector<math::SymbolId, 8> waiting{s}; // the symbols still to read (an or: any order), at any depth
  while (!waiting.empty()) {
    const math::Symbol &data = ctx.data(waiting.pop_back_val());
    if (data.kind == math::SymbolKind::var) {
      if (data.name == name) {
        return true;
      }
      continue;
    }
    for (const PolyId arg : data.args) {
      for (const math::Term &t : ctx.terms(arg)) {
        for (const math::Factor &f : ctx.factors(t.monomial)) {
          waiting.push_back(f.symbol);
        }
      }
    }
  }
  return false;
}

std::vector<XId> registerWidths(math::ExactExprs &exact, llvm::ArrayRef<PolyId> extents) {
  std::vector<XId> widths;
  widths.reserve(extents.size());
  for (const auto extent : extents)
    widths.push_back(exact.width(exact.size(extent)));
  return widths;
}

} // namespace
} // namespace marble::construct

namespace marble::declaration {

std::uint32_t CoordinatePolynomial::degree() const {
  std::uint32_t degree = 0;
  for (const auto &powers : coefficients | std::views::keys)
    degree = std::max(degree, std::ranges::fold_left(powers, 0U, std::plus<>()));
  return degree;
}

} // namespace marble::declaration

namespace marble::construct {

mlir::FailureOr<std::optional<CoordinatePolynomial>>
readCoordinatePolynomial(normalize::Queries &queries, PolyId polynomial, std::string_view axis, std::size_t k) {
  auto &ctx = queries.context();
  CoordinatePolynomial result;
  for (const math::Term &t : ctx.terms(polynomial)) {
    std::vector<std::uint32_t> exponents(k, 0);
    PolyId rest = ctx.constant(t.coefficient);
    for (const math::Factor &factor : ctx.factors(t.monomial)) {
      const math::Symbol &s = ctx.data(factor.symbol);
      if (s.kind == math::SymbolKind::var && s.name == axis) {
        if (s.path.size() > 1 || (k == 1) != s.path.empty() || (k > 1 && (s.path[0] == 0 || s.path[0] > k))) {
          return std::optional<CoordinatePolynomial>{};
        }
        exponents[k == 1 ? 0 : s.path[0] - 1] += factor.exponent;
        continue;
      }
      if (readsCoordinate(ctx, factor.symbol, axis)) {
        return std::optional<CoordinatePolynomial>{};
      }
      std::optional<PolyId> power = queries.answered(ctx.pow(ctx.symbol(factor.symbol), factor.exponent));
      std::optional<PolyId> next;
      if (power) {
        next = queries.answered(ctx.mul(rest, *power));
      }
      if (!next) {
        return mlir::failure();
      }
      rest = *next;
    }
    result.commonDenominator = math::lcm(result.commonDenominator, t.coefficient.denominator());
    const auto [at, fresh] = result.coefficients.try_emplace(exponents, rest);
    if (!fresh) {
      std::optional<PolyId> sum = queries.answered(ctx.add(at->second, rest));
      if (!sum) {
        return mlir::failure();
      }
      at->second = *sum;
    }
  }
  return std::optional(std::move(result));
}

mlir::FailureOr<BitPhaseCoefficients> phasesOfPolynomial(MatchContext &match, llvm::ArrayRef<PolyId> extents,
                                                         PolyId modulus, const CoordinatePolynomial &polynomial) {
  auto &exact = match.exact;
  auto &context = match.queries.context();
  const auto scaled = [&](PolyId coefficient) -> std::optional<XId> {
    const auto value = match.queries.answered(context.scale(coefficient, Rational(polynomial.commonDenominator)));
    return mlir::succeeded(value) ? std::optional(exact.size(*value)) : std::nullopt;
  };
  const auto zero = exact.number(Rational(0));
  auto widths = registerWidths(exact, extents);
  const auto divisor = scaled(modulus);
  if (!divisor)
    return mlir::failure();
  const CoordinatePolynomial::Powers constant(extents.size(), 0);
  std::vector<BitPhaseCoefficients::Monomial> monomials;
  monomials.reserve(polynomial.coefficients.size());
  XId offset = zero;
  for (const auto &[powers, coefficient] : polynomial.coefficients) {
    const auto numerator = scaled(coefficient);
    if (!numerator)
      return mlir::failure();
    monomials.push_back({.powers = powers, .coefficient = powers == constant ? zero : *numerator});
    if (powers == constant)
      offset = exact.size(coefficient);
  }
  return BitPhaseCoefficients{.widths = std::move(widths),
                              .modulus = *divisor,
                              .numerator = std::move(monomials),
                              .degree = polynomial.degree(),
                              .atZero = offset};
}

BitPhaseCoefficients phasesOfPolynomial(MatchContext &match, llvm::ArrayRef<PolyId> extents, PolyId modulus,
                                        const ShiftedFactors &polynomial) {
  auto &exact = match.exact;
  const auto divisor = exact.size(modulus);
  auto widths = registerWidths(exact, extents);
  BitPhaseCoefficients::ShiftedProduct product{.zeroOffsets = polynomial.zeroOffsets, .negative = polynomial.negative};
  product.offsets.reserve(polynomial.offsets.size());
  for (const auto offset : polynomial.offsets)
    product.offsets.push_back(exact.mod(offset, divisor));
  return {.widths = std::move(widths),
          .modulus = divisor,
          .numerator = std::move(product),
          .degree = static_cast<std::uint32_t>(polynomial.offsets.size()),
          .atZero = polynomial.atZero};
}

} // namespace marble::construct
