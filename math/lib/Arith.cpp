// Ring operations: add, sub and scale are linear in the number of terms, mul is quadratic, and
// add and mul are memoized by their arguments' ids, so nothing is expanded twice.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <array>
#include <format>

#include "Monomials.h"
#include "Store.h"

namespace marble::math {
namespace {

PolyId one_term(Context &ctx, const Rational &coefficient, std::vector<Factor> factors, Sort sort) {
  return detail::build(ctx, {detail::RawTerm{.coefficient = coefficient, .factors = std::move(factors)}}, sort);
}

} // namespace

PolyId Context::constant(const Rational &value) {
  return constant(value, value.is_integer() ? Sort::index : Sort::scalar);
}

PolyId Context::constant(const Rational &value, Sort sort) {
  if ((sort == Sort::index && !value.is_integer()) || sort == Sort::tuple) { // a polynomial is index or scalar
    detail::record_internal(*this,
                            math::internal_error(std::format("an index or tuple literal {}", value.text())).error());
    sort = Sort::scalar;
  }
  if (value.is_zero()) {
    return detail::zero(sort);
  }
  const MonomialId unit = detail::intern_monomial(*this, {});
  return detail::intern_poly(*this, {Term{.coefficient = value, .monomial = unit}}, sort);
}

PolyId Context::symbol(SymbolId symbol) {
  return one_term(*this, Rational(1), {Factor{.symbol = symbol}}, detail::symbol_sort(*this, data(symbol)));
}

// The scalar embedding as a plain value, for callers that cannot take a refusal (Python compares and hashes values by
// it): a refusal is recorded, and the next operation returns it. Metered operations embed through scalar_within.
PolyId Context::to_scalar(PolyId p) { return detail::recorded(*this, detail::scalar_within(*this, p, nullptr)); }

std::expected<PolyId, Error> Context::add(PolyId a, PolyId b) {
  return detail::metered(*this, [&] { return detail::add_within(*this, a, b, &detail::meter_of(*this)); });
}

std::expected<PolyId, Error> Context::sum(std::span<const PolyId> parts) {
  return detail::metered(*this, [&] { return detail::sum_within(*this, parts, &detail::meter_of(*this)); });
}

std::expected<PolyId, Error> Context::neg(PolyId a) { return scale(a, Rational(-1)); }

std::expected<PolyId, Error> Context::sub(PolyId a, PolyId b) {
  return detail::metered(*this, [&] { return detail::sub_within(*this, a, b, &detail::meter_of(*this)); });
}

std::expected<PolyId, Error> Context::scale(PolyId a, const Rational &factor) {
  return detail::metered(*this, [&] { return detail::scale(*this, a, factor, &detail::meter_of(*this)); });
}

std::expected<PolyId, Error> Context::mul(PolyId a, PolyId b) {
  return detail::metered(*this, [&]() -> std::expected<PolyId, Error> {
    return detail::mul_within(*this, a, b, detail::meter_of(*this));
  });
}

namespace detail {

std::expected<PolyId, Error> scalar_within(Context &ctx, PolyId p, Meter *meter) {
  using Walk = TraversalFrame<PolyId, std::expected<PolyId, Error>>;
  return Walk::run(p, [&](PolyId value) -> Walk {
    if (ctx.sort(value) == Sort::scalar) {
      co_return value;
    }
    Context::Store &store = ctx.store();
    if (const auto found = store.scalar_of.find(value.value()); found != store.scalar_of.end()) {
      co_return PolyId(found->second);
    }
    std::vector<RawTerm> raw;
    for (const Term &term : ctx.terms(value)) {
      RawTerm out{.coefficient = term.coefficient};
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol); // the arena never moves what it holds
        SymbolId embedded = factor.symbol;
        if (data.kind == SymbolKind::opaque && is_binder(data.op) && ctx.sort(data.args.back()) == Sort::index) {
          // A binder over an index body is re-interned with its body embedded. The copy is charged like a kept term,
          // since nested binders would otherwise embed far more than their operation pays for.
          MARBLE_CO_RETURN_IF_ERROR(charge(meter, SaturatingCount(data.args.size()) * kSumTermOps, "an embedding"));
          Symbol scalar = data; // a copy, its body embedded below
          MARBLE_CO_ASSIGN_OR_RETURN(scalar.args.back(), (co_await scalar.args.back()));
          embedded = intern_symbol(ctx, std::move(scalar));
        }
        out.factors.push_back(Factor{.symbol = embedded, .exponent = factor.exponent});
      }
      raw.push_back(std::move(out));
    }
    MARBLE_CO_TRY(out, build_within(ctx, std::move(raw), Sort::scalar, meter));
    if (meter_of(ctx).refusal()) {
      co_return std::unexpected(*meter_of(ctx).refusal());
    }
    store.scalar_of.memoize(value.value(), out.value());
    co_return out;
  });
}

std::expected<Sort, Error> joined(Context &ctx, std::span<PolyId> parts, Meter *meter) {
  Sort sort = Sort::index;
  for (const PolyId part : parts) {
    sort = joint(sort, ctx.sort(part));
  }
  if (sort == Sort::scalar) {
    for (PolyId &part : parts) {
      MARBLE_ASSIGN_OR_RETURN(part, scalar_within(ctx, part, meter));
    }
  }
  return sort;
}

std::expected<PolyId, Error> add_within(Context &ctx, PolyId a, PolyId b, Meter *meter) {
  std::array both = {a, b};
  MARBLE_TRY(both_sort, joined(ctx, both, meter));
  a = both[0];
  b = both[1];
  if (is_zero(a)) {
    return b;
  }
  if (is_zero(b)) {
    return a;
  }
  Context::Store &store = ctx.store();
  const std::uint64_t key = pair_key(std::min(a.value(), b.value()), std::max(a.value(), b.value()));
  if (const auto found = store.add_memo.find(key); found != store.add_memo.end()) {
    return PolyId(found->second);
  }
  const std::span<const Term> x = ctx.terms(a);
  const std::span<const Term> y = ctx.terms(b);
  // Both are canonical, so their sorted term lists merge in one pass, charged per term.
  MARBLE_RETURN_IF_ERROR(charge(meter, SaturatingCount(x.size() + y.size()) * kSumTermOps, "a sum"));
  std::vector<Term> merged;
  merged.reserve(x.size() + y.size());
  std::size_t i = 0;
  std::size_t j = 0;
  while (i < x.size() || j < y.size()) {
    const std::strong_ordering order = i == x.size()   ? std::strong_ordering::greater
                                       : j == y.size() ? std::strong_ordering::less
                                                       : compare_monomials(ctx, x[i].monomial, y[j].monomial);
    if (order < 0) {
      merged.push_back(x[i++]);
    } else if (order > 0) {
      merged.push_back(y[j++]);
    } else {
      MARBLE_RETURN_IF_ERROR(charge(meter, sum_ops(x[i].coefficient, y[j].coefficient), "a sum"));
      Rational sum = x[i].coefficient + y[j].coefficient;
      if (!sum.is_zero()) {
        merged.push_back(Term{.coefficient = std::move(sum), .monomial = x[i].monomial});
      }
      ++i;
      ++j;
    }
  }
  PolyId out;
  if (store.polys[a.value()].has_power && store.polys[b.value()].has_power && !powers_canonical(ctx, merged)) {
    // Like powers whose constants are close merge (canonical_powers), which comparing monomials misses: 2^(n + 1) + 2^n
    MARBLE_ASSIGN_OR_RETURN(out, sum_terms(ctx, std::move(merged), both_sort, meter));
  } else {
    out = intern_poly(ctx, std::move(merged), both_sort);
  }
  store.add_memo.memoize(key, out.value());
  return out;
}

std::expected<PolyId, Error> sub_within(Context &ctx, PolyId a, PolyId b, Meter *meter) {
  MARBLE_TRY(minus, scale(ctx, b, Rational(-1), meter));
  return add_within(ctx, a, minus, meter);
}

std::expected<PolyId, Error> scale(Context &ctx, PolyId a, const Rational &factor, Meter *meter) {
  const Sort sort = ctx.sort(a) == Sort::index && factor.is_integer() ? Sort::index : Sort::scalar; // joint
  if (sort == Sort::scalar) {
    MARBLE_ASSIGN_OR_RETURN(a, scalar_within(ctx, a, meter));
  }
  if (factor.is_zero() || is_zero(a)) {
    return zero(sort);
  }
  if (factor == Rational(1)) {
    return a;
  }
  std::vector<Term> scaled(ctx.terms(a).begin(), ctx.terms(a).end());
  for (Term &term : scaled) {
    MARBLE_RETURN_IF_ERROR(charge(
        meter, product_ops(term.coefficient, factor) + (built_ops(term.coefficient) + built_ops(factor)), "a product"));
    term.coefficient *= factor;
  }
  if (ctx.store().polys[a.value()].has_power && !powers_canonical(ctx, scaled)) {
    return sum_terms(ctx, std::move(scaled), sort, meter); // a power takes the factor's part in its prime: 8 * 2^n
  }
  return intern_poly(ctx, std::move(scaled), sort); // the same monomials, in the same order
}

} // namespace detail
} // namespace marble::math
