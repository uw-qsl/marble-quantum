// Predicates on values (Predicates.h): what kind of polynomial a value is, read off its form.

#include "Predicates.h"

#include <algorithm>

#include "Store.h"
#include "marble/math/AffineBounds.h"

namespace marble::math::detail {

std::expected<std::optional<AffineAtMinima>, Error> affine_at_minima(const Context &ctx, PolyId expression,
                                                                     Meter &meter) {
  auto &memo = ctx.store().affine_minima;
  if (const auto found = memo.find(expression.value()); found != memo.end()) {
    return found->second;
  }
  AffineAtMinima result;
  const auto terms = ctx.terms(expression);
  for (const Term &term : terms) {
    const auto factors = ctx.factors(term.monomial);
    if (factors.empty()) {
      continue;
    }
    if (factors.size() != 1 || factors.front().exponent != 1 ||
        ctx.data(factors.front().symbol).kind != SymbolKind::param) {
      return std::nullopt;
    }
    result.increases |= term.coefficient.sign() > 0;
    result.decreases |= term.coefficient.sign() < 0;
  }
  for (const Term &term : terms) {
    const auto factors = ctx.factors(term.monomial);
    Rational contribution = term.coefficient;
    if (!factors.empty()) {
      const Rational minimum(ctx.domain().minimum(ctx.data(factors.front().symbol).name));
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::product_ops(contribution, minimum), "an affine sign"));
      contribution *= minimum;
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::sum_ops(result.value, contribution), "an affine sign"));
    result.value += contribution;
  }

  memo.memoize(expression.value(), result);
  return result;
}

std::optional<std::pair<SymbolId, ComparisonWeights>> comparison_weights(const Context &ctx, PolyId value) {
  const auto terms = ctx.terms(value);
  if (terms.empty() || terms.size() > 2) {
    return std::nullopt;
  }
  const auto factors = ctx.factors(terms.front().monomial);
  if (factors.size() != 1 || factors.front().exponent != 1) {
    return std::nullopt;
  }
  const auto predicate = factors.front().symbol;
  const auto &symbol = ctx.data(predicate);
  if (symbol.kind != SymbolKind::opaque || (symbol.op != OpaqueOp::eq && symbol.op != OpaqueOp::lt)) {
    return std::nullopt;
  }
  if (terms.size() == 2 && !ctx.factors(terms.back().monomial).empty()) {
    return std::nullopt;
  }
  const Rational constant = terms.size() == 2 ? terms.back().coefficient : Rational(0);
  return std::pair(predicate,
                   ComparisonWeights{.when_false = constant, .when_true = constant + terms.front().coefficient});
}

std::optional<Comparison> comparison_of(const Context &ctx, PolyId value) {
  if (const auto comparison = comparison_weights(ctx, value)) {
    const auto &[predicate, weights] = *comparison;
    if (weights == ComparisonWeights{.when_false = Rational(0), .when_true = Rational(1)}) {
      return Comparison{.predicate = predicate, .is_complemented = false};
    }
    if (weights == ComparisonWeights{.when_false = Rational(1), .when_true = Rational(0)}) {
      return Comparison{.predicate = predicate, .is_complemented = true};
    }
  }
  return std::nullopt;
}

bool in_parameters(const Context &ctx, PolyId p) {
  for (const Term &term : ctx.terms(p)) {
    for (const Factor &factor : ctx.factors(term.monomial)) {
      if (ctx.data(factor.symbol).kind != SymbolKind::param) {
        return false;
      }
    }
  }
  return true;
}

bool is_exponent(const Context &ctx, PolyId p) { return in_parameters(ctx, p) && ctx.is_integral(p); }

std::optional<PowerBase> power_base_of(const Context &ctx, PolyId b) {
  if (const std::optional<Rational> literal = ctx.constant_value(b);
      literal.has_value() && literal->is_integer() && literal->sign() > 0) {
    return literal->numerator();
  }
  if (const std::optional<SymbolId> param = ctx.as_symbol(b);
      param.has_value() && ctx.data(*param).kind == SymbolKind::param) {
    return *param;
  }
  return std::nullopt;
}

bool is_size(const Context &ctx, PolyId p) {
  return ctx.is_integral(p) && std::ranges::all_of(ctx.terms(p), [&](const Term &term) {
           return std::ranges::all_of(ctx.factors(term.monomial), [&](const Factor &factor) {
             const SymbolKind kind = ctx.data(factor.symbol).kind;
             return kind == SymbolKind::param || kind == SymbolKind::power;
           });
         });
}

bool trivially_nonneg(const Context &ctx, PolyId p) {
  return in_parameters(ctx, p) &&
         std::ranges::all_of(ctx.terms(p), [](const Term &term) { return term.coefficient.sign() >= 0; });
}

} // namespace marble::math::detail

namespace marble::math {

std::expected<std::optional<Rational>, Error> affine_lower_bound(const Context &ctx, PolyId expression) {
  return detail::metered(ctx, [&]() -> std::expected<std::optional<Rational>, Error> {
    MARBLE_TRY(affine, detail::affine_at_minima(ctx, expression, detail::meter_of(ctx)));
    if (!affine || affine->decreases) {
      return std::nullopt;
    }
    return affine->value;
  });
}

} // namespace marble::math
