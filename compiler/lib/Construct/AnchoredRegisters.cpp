// The registers of an anchored family's system (Anchored.h): Qubits k, and their concatenation.

#include "Construct/Anchored.h"
#include "marble/Support/Check.h"

namespace marble::construct {

mlir::FailureOr<std::optional<math::PolyId>> registerWidth(MatchContext &cx, math::PolyId p) {
  math::Context &ctx = cx.queries.context();
  const std::span<const math::Term> terms = ctx.terms(p);
  if (terms.size() != 1) {
    return std::optional<math::PolyId>();
  }
  // 2^k is the power 2^(k) with the coefficient 1, 2^(k − c) the power 2^k with the coefficient 2^−c: a power of 2
  const math::Integer &top = terms[0].coefficient.numerator();
  const math::Integer &bottom = terms[0].coefficient.denominator();
  if (top != math::power2(math::trailing_zeros(top)) || bottom != math::power2(math::trailing_zeros(bottom))) {
    return std::optional<math::PolyId>();
  }
  const std::span<const math::Factor> factors = ctx.factors(terms[0].monomial);
  if (factors.size() != 1 || factors[0].exponent != 1) {
    return std::optional<math::PolyId>();
  }
  const math::Symbol &s = ctx.data(factors[0].symbol);
  if (s.kind != math::SymbolKind::power || s.prime != math::Integer(2)) {
    return std::optional<math::PolyId>();
  }
  const auto shift =
      static_cast<std::int64_t>(math::trailing_zeros(top)) - static_cast<std::int64_t>(math::trailing_zeros(bottom));
  const std::optional<math::PolyId> width =
      cx.queries.answered(ctx.add(s.args[0], ctx.constant(math::Rational(shift))));
  if (!width) {
    return mlir::failure(); // the meter's refusal, after its diagnostic
  }
  return width;
}

mlir::FailureOr<std::optional<math::PolyId>> systemWidth(MatchContext &cx, ShapeType shape) {
  const std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  math::Context &ctx = cx.queries.context();
  math::PolyId total = ctx.constant(math::Rational(0));
  for (const math::PolyId e : *extents) {
    MARBLE_CHECK(k, registerWidth(cx, e));
    if (!k->has_value()) {
      return std::optional<math::PolyId>();
    }
    const std::optional<math::PolyId> sum = cx.queries.answered(ctx.add(total, **k));
    if (!sum) {
      return mlir::failure();
    }
    total = *sum;
  }
  return extents->empty() ? std::optional<math::PolyId>() : std::optional(total);
}

} // namespace marble::construct
