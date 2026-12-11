// Products read off their factors (FactoredProducts.h).

#include "FactoredProducts.h"

#include <algorithm>

#include "Cost.h"
#include "Residues.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

bool free_indeterminate(const Context &ctx, SymbolId id) {
  const Symbol &symbol = ctx.data(id);
  if (symbol.kind == SymbolKind::param || symbol.kind == SymbolKind::var) {
    return true;
  }
  if (symbol.kind != SymbolKind::opaque) { // a power: c^m c^-m = 1
    return false;
  }
  const OpaqueOp op = symbol.op;
  return op != OpaqueOp::pow && op != OpaqueOp::im && op != OpaqueOp::exp && op != OpaqueOp::sqrt &&
         op != OpaqueOp::inv && op != OpaqueOp::eq && op != OpaqueOp::lt && op != OpaqueOp::spow;
}

// splitmix64: a value for an indeterminate, fixed by its id
std::uint64_t mixed(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return (x ^ (x >> 31U)) % kResiduePrime;
}
} // namespace

std::expected<std::optional<std::uint64_t>, Error>
free_ring_value(const Context &ctx, std::span<const std::pair<PolyId, std::uint64_t>> factors, Meter &meter) {
  std::uint64_t product = 1;
  for (const auto &[factor, copies] : factors) {
    std::uint64_t value = 0;
    for (const Term &term : ctx.terms(factor)) {
      const std::span<const Factor> powers = ctx.factors(term.monomial);
      MARBLE_RETURN_IF_ERROR(meter.spend_ops((SaturatingCount(powers.size()) + 1) * kVectorEntryOps, "a product"));
      MARBLE_TRY(coefficient, residue(term.coefficient, meter));
      if (!coefficient.has_value()) {
        return std::nullopt;
      }
      std::uint64_t monomial = *coefficient;
      for (const Factor &power : powers) {
        monomial = residue_product(monomial, residue_power(mixed(power.symbol.value()), power.exponent));
      }
      value = residue_sum(value, monomial);
    }
    product = residue_product(product, residue_power(value, copies));
  }
  return std::optional(product);
}

std::expected<bool, Error> over_free_indeterminates(const Context &ctx, PolyId p, Meter &meter) {
  for (const Term &term : ctx.terms(p)) {
    const std::span<const Factor> factors = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(meter.spend_ops((SaturatingCount(factors.size()) + 1) * kVectorEntryOps, "a product"));
    if (!std::ranges::all_of(factors, [&](const Factor &factor) { return free_indeterminate(ctx, factor.symbol); })) {
      return false;
    }
  }
  return true;
}

std::expected<std::optional<NormalProduct>, Error>
normal_product(Context &ctx, std::span<const std::pair<PolyId, std::uint64_t>> factors, Meter &meter) {
  NormalProduct out;
  // c^m within the budget's bits for a number, else no normal form: a power past it would be a refusal. The power and
  // its product with the coefficient are each charged before they are computed.
  const auto power_of = [&](const Rational &c, std::uint64_t copies) -> std::expected<std::optional<Rational>, Error> {
    const SaturatingCount bits = SaturatingCount(c.numerator_bits() + c.denominator_bits()) * copies;
    if (!bits.atMost(meter.budget().number_bits).has_value()) {
      return std::nullopt;
    }
    if (copies == 1) { // the number itself, no power to build
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(out.coefficient, c), "a product"));
      return std::optional(c);
    }
    MARBLE_TRY(power, pow_charged(c, copies, meter));
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(out.coefficient, power), "a product"));
    return std::optional(power);
  };
  for (const auto &[written, copies] : factors) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(kVectorEntryOps), "a product"));
    if (copies == 0) {
      continue;
    }
    MARBLE_TRY(p, scalar_within(ctx, written, &meter)); // an index factor equals its embedding
    if (const std::optional<Rational> c = ctx.constant_value(p); c.has_value()) {
      if (c->is_zero()) {
        return std::optional(NormalProduct{.coefficient = Rational(0)});
      }
      MARBLE_TRY(power, power_of(*c, copies));
      if (!power.has_value()) {
        return std::nullopt;
      }
      out.coefficient *= *power;
      continue;
    }
    // the content, a gcd over the coefficients, charged by their sizes before it is taken
    SaturatingCount content_ops(0);
    for (const Term &term : ctx.terms(p)) {
      const std::uint64_t size =
          limbs(std::max(term.coefficient.numerator_bits(), term.coefficient.denominator_bits()));
      content_ops = content_ops + gcd_ops(size, size);
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(content_ops, "a product"));
    Rational unit = ctx.content(p);
    if (ctx.terms(p).front().coefficient.sign() < 0) {
      unit = -unit;
    }
    MARBLE_TRY(inverse, math::divide(Rational(1), unit));
    MARBLE_TRY(primitive, scale(ctx, p, inverse, &meter));
    MARBLE_TRY(power, power_of(unit, copies));
    if (!power.has_value()) {
      return std::nullopt;
    }
    out.coefficient *= *power;
    out.factors.emplace_back(primitive.value(), copies);
  }
  // equal primitive parts merged, in id order: an order of the multiset, not of the canonical one, as only equality
  // reads it
  marble::sort(out.factors, [](const auto &x, const auto &y) { return x.first < y.first; });
  std::vector<std::pair<std::uint32_t, std::uint64_t>> merged;
  for (const auto &[id, copies] : out.factors) {
    if (!merged.empty() && merged.back().first == id) {
      merged.back().second += copies;
    } else {
      merged.emplace_back(id, copies);
    }
  }
  out.factors = std::move(merged);
  return std::optional(std::move(out));
}

} // namespace marble::math::detail
