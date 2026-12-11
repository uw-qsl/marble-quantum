// A product's sign and range read off its factors (Interval.h's nonneg and factored_interval): each factor's range is
// small and memoized, and the product's ends are kept as products of the factors' ends, never multiplied out.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "Canonicalizer.h"
#include "Cost.h"
#include "FastPathChecks.h"
#include "FormulaArena.h"
#include "Predicates.h"
#include "ProductFactors.h"
#include "Store.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Denotation.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::math {
namespace {

using detail::FactorSign;
using detail::SignedFactor;

// A factor's sign from its range, with the range's ends as formulas: computed once per factor and scope.
std::expected<SignedFactor, Error> computed_sign(Context &ctx, Formulas &formulas, ExprId factor, const Scope &scope) {
  const Formula &written = node(formulas, factor);
  if (written.op == FormulaOp::integer || written.op == FormulaOp::rational) {
    const int sign = written.number.sign();
    const PolyId value = ctx.constant(written.number);
    return SignedFactor{.sign = sign == 0  ? FactorSign::zero
                                : sign > 0 ? FactorSign::positive
                                           : FactorSign::negative,
                        .range = Interval{.lo = value, .hi = value, .lo_form = factor, .hi_form = factor},
                        .low_form = factor,
                        .high_form = factor};
  }
  if (!index_up_to_conj(formulas, factor)) {
    return SignedFactor{};
  }
  MARBLE_TRY(range, interval(ctx, formulas, factor, scope));
  if (!range.has_value()) {
    return SignedFactor{};
  }
  SignedFactor out{.range = range};
  if (ctx.constant_value(range->lo) == Rational(0) && ctx.constant_value(range->hi) == Rational(0)) {
    out.sign = FactorSign::zero;
    return out;
  }
  // its values are integers: at least 1 is positive, at most -1 negative
  const PolyId one = ctx.constant(Rational(1));
  MARBLE_TRY(low_less_one, ctx.sub(range->lo, one));
  MARBLE_TRY(minus_high, ctx.neg(range->hi));
  MARBLE_TRY(minus_high_less_one, ctx.sub(minus_high, one));
  MARBLE_TRY(positive, nonneg(ctx, low_less_one));
  MARBLE_TRY(low, nonneg(ctx, range->lo));
  MARBLE_TRY(negative, nonneg(ctx, minus_high_less_one));
  MARBLE_TRY(high, nonneg(ctx, minus_high));
  if (positive == Tri::true_ || low == Tri::true_) {
    out.sign = positive == Tri::true_ ? FactorSign::positive : FactorSign::nonnegative;
  } else if (negative == Tri::true_ || high == Tri::true_) {
    out.sign = negative == Tri::true_ ? FactorSign::negative : FactorSign::nonpositive;
  } else {
    out.sign = low == Tri::false_ && high == Tri::false_ ? FactorSign::crosses_zero : FactorSign::undecided;
    return out;
  }
  MARBLE_ASSIGN_OR_RETURN(out.low_form, end_formula(ctx, formulas, *range, Bound::lo, ctx.budget()));
  MARBLE_ASSIGN_OR_RETURN(out.high_form, end_formula(ctx, formulas, *range, Bound::hi, ctx.budget()));
  return out;
}

// A factor's sign, kept per factor and scope (`scope_id`, the scope interned) where the factor reads no bound
// variable: the k pieces a peel makes of one product read each of its factors once, so each piece costs its factors'
// look-ups.
std::expected<SignedFactor, Error> signed_factor(Context &ctx, Formulas &formulas, ExprId factor, const Scope &scope,
                                                 std::uint32_t scope_id) {
  auto &saved = ctx.store().signed_factors;
  const std::uint64_t key = detail::pair_key(factor.value(), scope_id);
  const bool keep = formulas.arena().at(factor).free_bound == 0;
  if (const auto found = saved.find(key); keep && found != saved.end()) {
    return found->second;
  }
  MARBLE_TRY(computed, computed_sign(ctx, formulas, factor, scope));
  if (keep) {
    saved.memoize(key, computed);
  }
  return computed;
}

bool at_most_zero(FactorSign sign) { return sign == FactorSign::negative || sign == FactorSign::nonpositive; }
bool odd(const Integer &copies) { return !denotation::mod(copies, Integer(2)).is_zero(); }

// A product's sign from its factors' (the factors view, with multiplicities): 0 if a factor is 0; else at least 0 where
// the factors at most 0 are an even number, counted with their multiplicities, an even power being at least 0
// whatever its base; below 0 where they are odd and every factor is strictly signed. A factor whose range crosses zero,
// at an odd power, leaves it unknown, which is what the product's range answers then too. nullopt where a
// factor at an odd power has an undecided sign: the product's range decides then. Work: one range and at most four
// decisions per distinct factor, each on that factor's ends.
std::expected<std::optional<Tri>, Error> product_sign(Context &ctx, Formulas &formulas, ExprId product,
                                                      const Scope &scope, std::uint32_t scope_id) {
  MARBLE_TRY(factors, detail::count_product_factors(ctx, formulas, product));
  bool zero = false;
  bool odd_negatives = false;
  bool strict = true;
  bool crossing_at_odd_power = false;
  bool undecided = false;
  for (const auto &[factor, copies] : factors) {
    MARBLE_RETURN_IF_ERROR(detail::meter_of(ctx).spend_ops(SaturatingCount(detail::kVectorEntryOps), "a sign"));
    const bool at_odd_power = odd(copies);
    MARBLE_TRY(signed_, signed_factor(ctx, formulas, ExprId(factor), scope, scope_id));
    const FactorSign sign = signed_.sign;
    zero = zero || sign == FactorSign::zero;
    odd_negatives = odd_negatives != (at_most_zero(sign) && at_odd_power);
    strict = strict && (sign == FactorSign::positive || sign == FactorSign::negative);
    crossing_at_odd_power = crossing_at_odd_power || (sign == FactorSign::crosses_zero && at_odd_power);
    undecided = undecided || (sign == FactorSign::undecided && at_odd_power);
  }
  if (zero) {
    return std::optional(Tri::true_);
  }
  if (crossing_at_odd_power) {
    return std::optional(Tri::unknown);
  }
  if (undecided) {
    return std::optional<Tri>();
  }
  if (!odd_negatives) {
    return std::optional(Tri::true_);
  }
  return std::optional(strict ? Tri::false_ : Tri::unknown);
}

std::expected<ExprId, Error> negated(const Context &ctx, Formulas &formulas, ExprId e) {
  return formula(formulas, Formula{.op = FormulaOp::neg, .args = {e}}, ctx.budget());
}

} // namespace

namespace {

// The sign the range's ends decide: true where the low end is decided at least 0, false where the high end is decided
// below 0. The reference of nonneg's product path.
std::expected<Tri, Error> range_sign(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  MARBLE_TRY(range, interval(ctx, formulas, e, scope));
  if (!range.has_value()) {
    return Tri::unknown;
  }
  MARBLE_TRY(low, nonneg(ctx, range->lo));
  if (low == Tri::true_ || range->lo == range->hi) {
    return low;
  }
  MARBLE_TRY(high, nonneg(ctx, range->hi));
  return high == Tri::false_ ? Tri::false_ : Tri::unknown;
}

} // namespace

std::expected<Tri, Error> nonneg(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  if (!index_up_to_conj(formulas, e)) {
    return Tri::unknown; // a number that is no Index has no range
  }
  return detail::metered(ctx, [&]() -> std::expected<Tri, Error> {
    if (reads_as_product(formulas, e)) {
      MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
      MARBLE_TRY(scope_id, detail::intern_scope(ctx, sized->scope));
      MARBLE_TRY(by_factors, product_sign(ctx, formulas, e, scope, scope_id));
      if (by_factors.has_value()) {
        // the factors' signs against the range's where both decide (FastPathChecks.h): the range may decide less
        if constexpr (detail::kChecksFastPaths) {
          const std::optional<Tri> reference =
              detail::checked_reference(ctx, [&] { return range_sign(ctx, formulas, e, scope); });
          if (reference.has_value() && *reference != Tri::unknown && *by_factors != Tri::unknown &&
              *reference != *by_factors) {
            const auto name = [](Tri sign) { return sign == Tri::true_ ? "at least 0" : "below 0"; };
            return detail::fast_path_fault("nonneg", "the factors' signs", name(*by_factors), name(*reference),
                                           text(formulas, e, ctx.budget()));
          }
        }
        return *by_factors;
      }
    }
    return range_sign(ctx, formulas, e, scope);
  });
}

std::expected<std::optional<FactoredInterval>, Error> factored_interval(Context &ctx, Formulas &formulas, ExprId e,
                                                                        const Scope &scope) {
  if (!index_up_to_conj(formulas, e) || !reads_as_product(formulas, e)) {
    return std::nullopt;
  }
  return detail::metered(ctx, [&]() -> std::expected<std::optional<FactoredInterval>, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    MARBLE_TRY(scope_id, detail::intern_scope(ctx, sized->scope));
    MARBLE_TRY(factors, detail::count_product_factors(ctx, formulas, e));
    // The product is s · Π g_i^m_i with every g_i at least 0 on its range [a_i, b_i] (a factor at most 0 is -g_i, g_i
    // on [-hi, -lo]): it ranges over [Π a_i^m_i, Π b_i^m_i], or [-Π b_i^m_i, -Π a_i^m_i] for s = -1.
    FactoredInterval out;
    std::vector<ExprId> lows;
    std::vector<ExprId> highs;
    bool negative = false;
    for (const auto &[factor, copies] : factors) {
      MARBLE_RETURN_IF_ERROR(detail::meter_of(ctx).spend_ops(SaturatingCount(detail::kVectorEntryOps), "a range"));
      const std::optional<std::uint64_t> count = copies.as_natural_at_most(UINT32_MAX);
      if (!count.has_value()) {
        return std::nullopt;
      }
      MARBLE_TRY(signed_, signed_factor(ctx, formulas, ExprId(factor), scope, scope_id));
      const FactorSign sign = signed_.sign;
      if (sign == FactorSign::crosses_zero || sign == FactorSign::undecided || !signed_.range.has_value() ||
          (sign != FactorSign::zero && (!signed_.low_form.has_value() || !signed_.high_form.has_value()))) {
        return std::nullopt;
      }
      const Interval &range = *signed_.range;
      if (sign == FactorSign::zero) {
        MARBLE_TRY(zero, formula(formulas, Formula{.number = Rational(0)}, ctx.budget()));
        const FactoredEnd end{.factors = {{ctx.constant(Rational(0)), 1}}, .form = zero};
        return std::optional(FactoredInterval{.lo = end, .hi = end});
      }
      ExprId low_form = *signed_.low_form;   // NOLINT(bugprone-unchecked-optional-access): checked above
      ExprId high_form = *signed_.high_form; // NOLINT(bugprone-unchecked-optional-access): checked above
      PolyId low = range.lo;
      PolyId high = range.hi;
      if (at_most_zero(sign)) {
        MARBLE_ASSIGN_OR_RETURN(low, ctx.neg(range.hi));
        MARBLE_ASSIGN_OR_RETURN(high, ctx.neg(range.lo));
        MARBLE_TRY(minus_high_form, negated(ctx, formulas, high_form));
        MARBLE_TRY(minus_low_form, negated(ctx, formulas, low_form));
        low_form = minus_high_form;
        high_form = minus_low_form;
        negative = negative != odd(copies);
      }
      out.lo.factors.emplace_back(low, *count);
      out.hi.factors.emplace_back(high, *count);
      const auto powered = [&](ExprId base) -> std::expected<ExprId, Error> {
        if (*count == 1) {
          return base;
        }
        MARBLE_TRY(exponent,
                   formula(formulas, Formula{.number = Rational(static_cast<std::int64_t>(*count))}, ctx.budget()));
        return formula(formulas, Formula{.op = FormulaOp::pow, .args = {base, exponent}}, ctx.budget());
      };
      MARBLE_TRY(low_power, powered(low_form));
      MARBLE_TRY(high_power, powered(high_form));
      lows.push_back(low_power);
      highs.push_back(high_power);
    }
    const auto product = [&](std::vector<ExprId> parts) -> std::expected<ExprId, Error> {
      if (parts.size() == 1) {
        return parts.front();
      }
      return formula(formulas, Formula{.op = FormulaOp::mul, .args = std::move(parts)}, ctx.budget());
    };
    MARBLE_ASSIGN_OR_RETURN(out.lo.form, product(std::move(lows)));
    MARBLE_ASSIGN_OR_RETURN(out.hi.form, product(std::move(highs)));
    if (negative) { // [-Π b, -Π a]
      std::swap(out.lo, out.hi);
      out.lo.negative = true;
      out.hi.negative = true;
      MARBLE_ASSIGN_OR_RETURN(out.lo.form, negated(ctx, formulas, out.lo.form));
      MARBLE_ASSIGN_OR_RETURN(out.hi.form, negated(ctx, formulas, out.hi.form));
    }
    return std::optional(std::move(out));
  });
}

std::expected<std::optional<Rational>, Error> constant_value(const Context &ctx, const FactoredEnd &end) {
  Rational value(end.negative ? -1 : 1);
  for (const auto &[factor, copies] : end.factors) {
    const std::optional<Rational> c = ctx.constant_value(factor);
    if (!c.has_value()) {
      return std::nullopt;
    }
    const SaturatingCount bits = SaturatingCount(c->numerator_bits() + c->denominator_bits()) * copies;
    if (!bits.atMost(ctx.budget().number_bits).has_value()) {
      return std::nullopt; // a number past the budget's bits is not written out
    }
    if (copies == 1) { // the factor itself, no power to build
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(value, *c), "a range's end"));
      value *= *c;
      continue;
    }
    MARBLE_TRY(power, detail::pow_charged(*c, copies, detail::meter_of(ctx)));
    MARBLE_RETURN_IF_ERROR(ctx.spend_ops(detail::product_ops(value, power), "a range's end"));
    value *= power;
  }
  return std::optional(value);
}

} // namespace marble::math
