// Step 6 of the decider: a search of the small box {k_p, ..., k_p + 4}^P for a point where e < 0, so that a mixed
// answer comes with a concrete witness. The box and its walk live in WitnessBox.h, shared with find_point (Points.cpp).

#include <limits>
#include <utility>
#include <vector>

#include "Evaluator.h"
#include "WitnessBox.h"

namespace marble::math::detail {

// Step 6: e at every point of {k_p, ..., k_p + 4}^P, in lexicographic order of the parameters' names, then the
// variables', each variable below its extent. mixed means both signs occur, so the search answers only once it has
// seen e < 0 (the witness, the first such point) and e >= 0. Each point is evaluated in a probe (Probe) charged to the
// meter: a value past a budget at one point only skips that point (the search is optional, and a witness stands
// whatever other points are skipped), while a refusal of the work refuses the decision.
std::expected<std::optional<Assignment>, Error>
witness_search(const Context &ctx, PolyId e, const LocalVariables &variables, const Scope &scope, Meter &meter) {
  const Box box = make_box(ctx, variables, ctx.terms(e).size(), {}, nullptr, false);
  if (!box.searched) {
    return std::nullopt;
  }
  // e's terms' powers, sized before any evaluation: at a point where a term's powers together would pass
  // kMostNumberBits (2^n at n = 2^100, or 2^n 3^n 5^n there), e is not evaluated and the point is skipped, as one past
  // a budget is.
  std::vector<std::vector<std::pair<const Symbol *, std::uint32_t>>> powers;
  for (const Term &term : ctx.terms(e)) {
    std::vector<std::pair<const Symbol *, std::uint32_t>> own;
    for (const Factor &factor : ctx.factors(term.monomial)) {
      if (const Symbol &data = ctx.data(factor.symbol); data.kind == SymbolKind::power) {
        own.emplace_back(&data, factor.exponent);
      }
    }
    if (!own.empty()) {
      powers.push_back(std::move(own));
    }
  }
  std::optional<Assignment> negative;
  bool nonnegative = false;
  bool abandoned = false;
  const auto visit = [&](const Assignment &at) -> std::expected<bool, Error> {
    Probe probe(meter);
    const auto lookup = [&](std::string_view name, std::span<const Integer> index) {
      return declared_lookup(ctx, at, probe.meter(), name, index);
    };
    Evaluator evaluator(&ctx, &at, lookup, &probe.meter());
    for (const auto &own : powers) {
      SaturatingCount bits(0);
      bool unread = false; // an exponent not evaluated here: the point is skipped
      for (const auto &[power, times] : own) {
        const std::expected<Rational, Error> exponent = evaluator.poly(power->args.front());
        Integer base = power->prime;
        if (!power->name.empty()) {
          const std::optional<SymbolId> param =
              find_symbol(ctx, Symbol{.kind = SymbolKind::param, .name = power->name});
          const Integer *given = param.has_value() ? at.find(*param) : nullptr;
          base = given != nullptr ? *given : Integer(0);
        }
        if (!exponent.has_value()) {
          unread = true;
          continue;
        }
        const bool unit = abs(base) <= Integer(1); // 0, 1 or -1: a power of a bit
        bits = bits + (unit ? SaturatingCount(1) : most_power_bits(abs(base), count_of(exponent->numerator()) * times));
      }
      if (unread || bits.exceeds(kMostNumberBits)) {
        MARBLE_RETURN_IF_ERROR(probe.charge(meter, "a witness point"));
        return false; // past a budget here: the next point (a witness is a point, whatever others are skipped)
      }
    }
    const std::expected<Rational, Error> value = evaluator.poly(e);
    MARBLE_RETURN_IF_ERROR(probe.charge(meter, "a witness point"));
    if (!value.has_value()) {
      if (value.error().code == ErrorCode::internal) {
        return meter.refuse(value.error());
      }
      if (value.error().code == ErrorCode::budget_exceeded) {
        return false;
      }
      abandoned = true; // e cannot be evaluated here: a bound variable, or a scalar table's lookup
      return true;
    }
    if (value->sign() < 0 && !negative.has_value()) {
      negative = at;
    } else if (value->sign() >= 0) {
      nonnegative = true;
    }
    return negative.has_value() && nonnegative;
  };
  MARBLE_TRY(walked, walk_points(ctx, box, scope, meter, visit));
  if (walked == Walk::abandoned || abandoned || !negative.has_value() || !nonnegative) {
    return std::nullopt;
  }
  return negative;
}

} // namespace marble::math::detail
