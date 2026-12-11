// Range analysis (Interval.h): sizes. A binder's extents, a formula of literals and parameters as the front end
// reads a size, and bits(x).

#include <algorithm>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "Predicates.h"
#include "Ranges.h"

namespace marble::math::detail {

std::expected<std::optional<PolyId>, Error> bits_of(Context &ctx, PolyId x, Meter &meter) {
  if (const std::optional<Rational> value = ctx.constant_value(x); value.has_value()) {
    if (!value->is_integer() || value->sign() <= 0) {
      return std::nullopt;
    }
    const Integer below = value->numerator() - Integer(1);
    return ctx.constant(Rational(Integer(static_cast<std::int64_t>(below.is_zero() ? 0 : below.bits()))));
  }
  // x = 2^a + c, c its constant term: 2^k 2^M with a = M + k, a prime's power keeping its exponent's constant and the
  // coefficient a power of 2 only where no power takes it (2^(n - 1) is one power; a = M + k holds either way).
  const Rational c = constant_term(ctx, x);
  MARBLE_TRY(rest, sub_within(ctx, x, ctx.constant(c), &meter));
  const std::span<const Term> terms = ctx.terms(rest);
  if (terms.size() != 1 || terms[0].coefficient.sign() <= 0 || ctx.factors(terms[0].monomial).size() != 1) {
    return std::nullopt;
  }
  const std::int64_t k = valuation(terms[0].coefficient, Integer(2));
  if (times_prime_power(terms[0].coefficient, Integer(2), -k) != Rational(1)) {
    return std::nullopt;
  }
  const Factor factor = ctx.factors(terms[0].monomial)[0];
  const Symbol &power = ctx.data(factor.symbol);
  if (power.kind != SymbolKind::power || !power.name.empty() || power.prime != Integer(2) || factor.exponent != 1) {
    return std::nullopt;
  }
  MARBLE_TRY(a, add_within(ctx, power.args.front(), ctx.constant(Rational(k)), &meter));
  if (c.is_zero()) {
    return a;
  }
  const PolyId constant = ctx.constant(c);
  if (c.sign() > 0) { // c <= 2^a
    MARBLE_TRY(gap, sub_within(ctx, rest, constant, &meter));
    MARBLE_TRY(within, proved_nonneg(ctx, gap, meter));
    if (within) {
      return add_within(ctx, a, ctx.constant(Rational(1)), &meter);
    }
  }
  if (c.sign() < 0) { // -c + 1 <= 2^(a - 1)
    MARBLE_TRY(lower, sub_within(ctx, a, ctx.constant(Rational(1)), &meter));
    MARBLE_TRY(half, power_within(ctx, Integer(2), lower, meter));
    MARBLE_TRY(shifted, add_within(ctx, half, ctx.constant(c - Rational(1)), &meter));
    MARBLE_TRY(within, proved_nonneg(ctx, shifted, meter));
    if (within) {
      return a;
    }
  }
  return std::nullopt;
}

bool Ranges::is_size(PolyId extent) {
  if (const auto found = sizes_.find(extent.value()); found != sizes_.end()) {
    return found->second;
  }
  const bool out = decide_size(extent);
  if (!meter_.exhausted()) {
    sizes_.emplace(extent.value(), out);
  }
  return out;
}

bool Ranges::decide_size(PolyId extent) {
  for (const Term &term : ctx_.terms(extent)) {
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      const Symbol &data = ctx_.data(factor.symbol); // the arena never moves what it holds (Store.h)
      if (data.kind == SymbolKind::power && nonneg(data.args.front()) != Tri::true_) {
        return false;
      }
    }
  }
  return nonneg(less_one(extent)) == Tri::true_;
}

Ranges::Step<std::optional<std::vector<PolyId>>> Ranges::extents(std::span<const ExprId> shape) {
  std::vector<PolyId> out;
  out.reserve(shape.size());
  for (const ExprId extent : shape) {
    MARBLE_CO_TRY(size, (co_await parameters_only(extent)));
    if (!size.has_value() || !is_size(*size)) {
      co_return std::nullopt;
    }
    out.push_back(*size);
  }
  co_return out;
}

Ranges::Step<std::optional<PolyId>> Ranges::parameters_form(ExprId e, FormulaUnderBinders key) {
  MARBLE_CO_RETURN_IF_ERROR(meter_.spend(1, "a size"));
  MARBLE_CO_TRY(form, (co_await forms_.form_of(e)));
  const Context::Store::PolyEntry &entry = ctx_.store().polys[form.value()];
  const std::optional<PolyId> out = entry.reads_a_variable() ? std::nullopt : std::optional(form);
  parameters_.emplace(key, out);
  co_return out;
}

} // namespace marble::math::detail
