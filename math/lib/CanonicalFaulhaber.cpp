// Closed forms of a sum in its canonical form (Canonical.h), by Faulhaber: Σ_{x<E} x^a = S_a(E), a polynomial in E with
// the Bernoulli numbers as coefficients (OpenPoly.h), so that a sum of a polynomial in its variable over a size is a
// polynomial in the sizes. Soundness: a binder's extents are sizes (extent_checked, is_size), each at least 1 on the
// whole domain, and S_a(E) is the sum for every integer E >= 0, so the polynomial equals the sum at every point of the
// domain, and Σ over a product of ranges is the product of the sums over the axes for a monomial (the extents do not
// read the binder's variables). Canonical forms stay within the budgets: a closed form past the degree or the nodes
// budget is not built, and the sum stays (not a refusal).

#include <algorithm>

#include "Canonicalizer.h"
#include "Evaluator.h"

namespace marble::math::detail {
namespace {

// C(terms + power, power), with enough precision to compare against the term limit. Each step at least
// doubles the count because the larger part is at least the smaller one, so the limit bounds the work logarithmically.
SaturatingCount binomial_within(std::uint64_t terms, std::uint64_t power, std::uint64_t limit) {
  const std::uint64_t smaller = std::min(terms, power);
  const SaturatingCount larger(std::max(terms, power));
  SaturatingCount count(1);
  for (std::uint64_t r = 1; r <= smaller && !count.exceeds(limit); ++r) {
    count = (count * (larger + r)).dividedBy(r);
  }
  return count;
}

} // namespace

std::optional<std::vector<std::uint32_t>> Canonicalizer::closable(std::span<const PolyId> shape, MonomialId inside,
                                                                  PolyId factor) {
  std::vector<std::uint32_t> exponents(shape.size(), 0);
  for (const Factor &f : ctx_.factors(inside)) {
    const Symbol &data = ctx_.data(f.symbol);
    const std::optional<std::size_t> axis =
        data.kind == SymbolKind::var && ctx_.store().symbols[f.symbol.value()].free_bound == 1
            ? component(data, shape.size())
            : std::nullopt;
    if (!axis.has_value()) {
      return std::nullopt; // a floor, a power or a lookup of the variable: not a polynomial in it
    }
    exponents[*axis] = f.exponent;
  }
  // The result's degree and terms, bounded: S_a(E) has degree (a + 1) deg E and at most C(t + a + 1, a + 1) terms
  // for the t terms of E, and E (a constant) a single one.
  const Budget &budget = meter_.budget();
  SaturatingCount degree(ctx_.degree(factor));
  SaturatingCount terms(ctx_.terms(factor).size());
  for (std::size_t j = 0; j < shape.size(); ++j) {
    if (ctx_.is_constant(shape[j])) {
      continue;
    }
    const std::uint64_t power = std::uint64_t{exponents[j]} + 1;
    degree = degree + SaturatingCount(power) * ctx_.degree(shape[j]);
    terms = terms * binomial_within(ctx_.terms(shape[j]).size(), power, budget.value_size);
  }
  if (degree.exceeds(budget.closed_sum_degree) || terms.exceeds(budget.value_size)) {
    return std::nullopt;
  }
  return exponents;
}

std::expected<PowerSums, Error> Canonicalizer::power_sums_to(std::uint32_t top, std::size_t axes) {
  auto numbers = bernoulli(std::size_t{top} + 1, meter_);
  if (!numbers.has_value()) {
    return std::unexpected(std::move(numbers).error());
  }
  PowerSums out;
  out.bernoulli = *std::move(numbers);
  out.extent_powers.assign(axes, std::vector<PolyId>{ctx_.constant(Rational(1))});
  return out;
}

std::expected<PolyId, Error> Canonicalizer::power_count(std::span<const PolyId> shape,
                                                        std::span<const std::uint32_t> exponents, PowerSums &sums) {
  PolyId out = ctx_.constant(Rational(1));
  for (std::size_t j = 0; j < shape.size(); ++j) {
    const std::uint32_t a = exponents[j];
    const auto [slot, added] = sums.sums.try_emplace({a, j}, PolyId(0));
    if (added) {
      std::vector<PolyId> &powers = sums.extent_powers[j];
      while (powers.size() <= std::size_t{a} + 1) {
        MARBLE_TRY(next, product(powers.back(), shape[j]));
        powers.push_back(next);
      }
      auto [row, built] = sums.rows.try_emplace(a);
      if (built) {
        MARBLE_RETURN_IF_ERROR(meter_.spend_ops(power_sum_ops(a, sums.bernoulli), "a closed-form sum"));
        row->second = power_sum(a, sums.bernoulli);
      }
      std::vector<PolyId> parts;
      for (std::size_t i = 0; i < row->second.size(); ++i) {
        if (!row->second[i].is_zero()) {
          MARBLE_TRY(part, scale(ctx_, powers[i], row->second[i], &meter_));
          parts.push_back(part);
        }
      }
      MARBLE_TRY(sum, sum_within(ctx_, parts, &meter_));
      slot->second = sum;
    }
    MARBLE_ASSIGN_OR_RETURN(out, product(out, slot->second));
  }
  return out;
}

} // namespace marble::math::detail
