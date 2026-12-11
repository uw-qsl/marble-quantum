// Step 3 of the decider: each power symbol c^m by a lower bound with a variable E >= 0.
//
// With m shifted (step 2) to k + m', k its constant term (m is a polynomial in parameters, Context::power), and m'
// with nonnegative coefficients:
// - for 0 < k <= the degree budget, c^m = c^k * c^(m') exactly (powers are Laurent powers of a nonzero base, or of a
//   parameter that may be 0 with m >= 0 decided, where the split holds too), and powers whose exponents differ only in
//   k share c^(m') and its E: d^(L' + 1) = d * d^(L'), just as 2^(n + 2) = 4 * 2^n;
// - for k < 0 and a prime base, c^(m') = c^|k| * c^m: e times c^|k| has e's sign, within the bits budget.
// Then c^(m'), or else c^m itself, is bounded below:
// - for a base of at least 2 on the box, by 1 + m' + E, where E = c^(m') - 1 - m' >= 0 for every integer exponent, when
//   m' is not negative at the box's corner (there 1 + m' only weakens e's bound) and, for the positive bound, has no
//   negative coefficient; else by E (c^m > 0);
// - for a parameter base of minimum 1, by 1 + E when the exponent is >= 0 on the box (d^m >= 1), else by E (a Laurent
//   power, positive);
// - for a minimum of 0, by E (d^m >= 0, its exponent decided >= 0 when it was made).

#include <algorithm>
#include <format>
#include <map>
#include <string>
#include <tuple>

#include "LocalForm.h"
#include "Store.h"

namespace marble::math::detail {
namespace {

bool nonneg_coefficients(const LocalPoly &p) {
  return std::ranges::all_of(p.terms(), [](const auto &t) { return t.second.sign() >= 0; });
}

Integer constant_of(const LocalPoly &p) {
  const auto found = p.terms().find({});
  return found != p.terms().end() ? found->second : Integer(0);
}

} // namespace

PowerBounds::PowerBounds(const Context *ctx, const LocalVariables *variables, const std::vector<Integer> *minima,
                         Meter *meter)
    : ctx_(*ctx), variables_(*variables), minima_(*minima), meter_(*meter), exponents_(variables->powers.size()) {}

Integer PowerBounds::least(std::size_t j) const {
  const Symbol &data = ctx_.data(variables_.powers[j]);
  return data.name.empty() ? data.prime : ctx_.domain().minimum(data.name);
}

std::expected<const LocalPoly *, Error> PowerBounds::exponent(std::size_t j) {
  if (const std::optional<LocalPoly> &cached = exponents_[j]; cached.has_value()) {
    return &*cached;
  }
  std::expected<LocalPoly, Error> shifted =
      to_local(ctx_, ctx_.data(variables_.powers[j]).args.front(), variables_, Integer(1), meter_)
          .and_then([&](LocalPoly local) { return shift(std::move(local), variables_, minima_, meter_); });
  if (!shifted.has_value()) {
    return std::unexpected(shifted.error());
  }
  return &exponents_[j].emplace(*std::move(shifted));
}

// c^k: a number, or (d' + least)^k for a parameter base d; nullopt past a budget, which refuses the decision.
std::optional<LocalPoly> PowerBounds::base_power(std::size_t j, std::uint32_t k) {
  const Symbol &data = ctx_.data(variables_.powers[j]);
  if (data.name.empty()) {
    std::expected<Integer, Error> value = pow_charged(data.prime, k, meter_);
    if (!value.has_value()) {
      meter_.refuse(value.error());
      return std::nullopt;
    }
    return LocalPoly::constant(variables_.vars(), *value);
  }
  const std::optional<SymbolId> param = find_symbol(ctx_, Symbol{.kind = SymbolKind::param, .name = data.name});
  const auto at = param.has_value() ? std::ranges::find(variables_.params, *param) : variables_.params.end();
  if (at == variables_.params.end()) {
    return std::nullopt;
  }
  const auto var = static_cast<std::size_t>(at - variables_.params.begin());
  LocalPoly power(variables_.vars());
  power.add({LocalPoly::Exponent{.variable = var, .power = k}}, Integer(1));
  std::expected<LocalPoly, Error> shifted = power.shifted(var, least(j), meter_);
  if (!shifted.has_value()) {
    meter_.refuse(shifted.error());
    return std::nullopt;
  }
  return *std::move(shifted);
}

std::expected<bool, Error> PowerBounds::differs() {
  for (std::size_t j = 0; j < variables_.powers.size(); ++j) {
    MARBLE_TRY(m, exponent(j));
    const Integer k = constant_of(*m);
    if (least(j) >= Integer(2) && k.sign() >= 0 && !nonneg_coefficients(m->plus(LocalPoly::constant(m->vars(), -k)))) {
      return true;
    }
  }
  return false;
}

std::expected<LocalPoly, Error> PowerBounds::replace(const LocalPoly &e, Bound bound) {
  std::expected<LocalPoly, Error> out = replace_with(e, bound);
  if (meter_.exhausted()) {
    return meter_.work_refusal("the decider's powers");
  }
  return out;
}

std::expected<LocalPoly, Error> PowerBounds::replace_with(LocalPoly e, Bound bound) {
  const std::size_t vars = variables_.vars();
  // The powers c^(k + m') that share c^(m'), by base and m': the variable E of the bound of c^(m').
  std::map<std::tuple<Integer, std::string, std::map<LocalPoly::Exponents, Integer>>, std::size_t> classes;
  for (std::size_t j = 0; j < variables_.powers.size(); ++j) {
    const Symbol &data = ctx_.data(variables_.powers[j]);
    MARBLE_TRY(m, exponent(j));
    const std::size_t var = variables_.params.size() + j;
    LocalPoly factor = LocalPoly::constant(vars, Integer(1)); // c^k
    LocalPoly rest = *m;                                      // m'
    const Integer k = constant_of(*m);
    const std::optional<std::uint64_t> magnitude = abs(k).as_natural_at_most(kMaxSplitDegree);
    const bool splits = !k.is_zero() && magnitude.has_value();
    LocalPoly without = splits ? m->plus(LocalPoly::constant(vars, -k)) : LocalPoly(vars);
    // Split when m' is >= 0 on the box and |k| at most kMaxSplitDegree (the decider's definition, not a budget);
    // else c^m is bounded whole.
    if (splits && nonneg_coefficients(without)) {
      if (k.sign() > 0) {
        if (std::optional<LocalPoly> power = base_power(j, static_cast<std::uint32_t>(*magnitude)); power.has_value()) {
          factor = *std::move(power);
          rest = std::move(without);
        }
      } else if (k.sign() < 0 && data.name.empty()) {
        std::expected<LocalPoly, Error> divided =
            pow_charged(data.prime, static_cast<std::uint64_t>(*magnitude), meter_).and_then([&](const Integer &f) {
              return e.divided(var, f, meter_);
            });
        if (!divided.has_value()) {
          return meter_.refuse(divided.error());
        }
        e = *std::move(divided);
        rest = std::move(without);
      }
    }
    const std::size_t e_var =
        classes
            .try_emplace({data.prime, data.name, rest.terms()}, variables_.params.size() + variables_.powers.size() + j)
            .first->second;
    const bool corner_nonneg = constant_of(rest).sign() >= 0;
    const bool rest_nonneg = nonneg_coefficients(rest);
    LocalPoly lower = LocalPoly::variable(vars, e_var);
    if (least(j) >= Integer(2) && corner_nonneg && (bound == Bound::growth || rest_nonneg)) { // c^(m') >= 1 + m'
      lower = lower.plus(LocalPoly::constant(vars, Integer(1))).plus(rest);
    } else if (least(j) >= Integer(1) && rest_nonneg) { // c^(m') >= 1
      lower = lower.plus(LocalPoly::constant(vars, Integer(1)));
    }
    MARBLE_TRY(value, factor.times(lower, meter_));
    MARBLE_ASSIGN_OR_RETURN(e, e.substituted(var, value, meter_));
  }
  return e;
}

} // namespace marble::math::detail
