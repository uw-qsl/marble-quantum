// Power symbols: prime^m and param^m; ConstantPowers.cpp splits a literal base into its primes (12^n = 2^(2n) * 3^n).
// A prime's power keeps its exponent's constant: 2^(n + 3) is one power, a term's coefficient gives its part in p to
// it (8 * 2^n is 2^(n + 3); PowerTerms.cpp), and like powers whose constants are near are one term; a constant
// exponent gives the number where it is one (past_any_number), else the power itself, an atom.

#include <algorithm>
#include <format>

#include "Monomials.h"
#include "Predicates.h"
#include "Store.h"
#include "marble/math/Faults.h"

namespace marble::math::detail {

Factor power_factor(Context &ctx, Symbol symbol, PolyId exponent) {
  symbol.args = {exponent};
  return Factor{.symbol = intern_symbol(ctx, std::move(symbol)), .exponent = 1};
}

std::expected<CanonicalMonomial, Error> power_of(Context &ctx, const PowerBase &base, PolyId exponent, Meter *meter) {
  const auto monomial = [&](Rational c, std::vector<Factor> factors) {
    return CanonicalMonomial{.coefficient = std::move(c), .monomial = intern_monomial(ctx, std::move(factors))};
  };
  const Integer *literal = std::get_if<Integer>(&base);
  if (literal != nullptr && *literal == Integer(1)) {
    return monomial(Rational(1), {}); // 1^e = 1 for every e
  }
  if (literal != nullptr) {
    if (literal->sign() <= 0) {
      return internal_error("power_of: a literal base is positive");
    }
    // A constant exponent k is the number p^k, under the bits budget; any other keeps its constant, so 2^(n + 3) is
    // one power and 2^(n - 5000) holds no number of 5,000 bits (the constants live in the exponents). A term's
    // coefficient gives its part in p to the power (canonical_powers, PowerTerms.cpp), so 8 * 2^n is 2^(n + 3) too.
    if (const std::optional<Rational> k = ctx.constant_value(exponent); k.has_value()) {
      if (!k->is_integer()) {
        return internal_error("power_of: a prime's exponent has integer coefficients");
      }
      if (k->is_zero()) {
        return monomial(Rational(1), {});
      }
      if (past_any_number(Rational(*literal), k->numerator())) {
        // past any number built: the power itself, an atom (2^(-2^100); its exponent is never refused for its size)
        return monomial(Rational(1),
                        {power_factor(ctx, Symbol{.kind = SymbolKind::power, .prime = *literal}, exponent)});
      }
      if (meter == nullptr) {
        return internal_error("power_of: an unmetered power has a constant exponent");
      }
      MARBLE_TRY(number, laurent_power(*literal, k->numerator(), *meter));
      return monomial(number, {});
    }
    return monomial(Rational(1), {power_factor(ctx, Symbol{.kind = SymbolKind::power, .prime = *literal}, exponent)});
  }
  const SymbolId param = std::get<SymbolId>(base);
  if (const std::optional<Rational> c = ctx.constant_value(exponent); c.has_value() && c->sign() >= 0) {
    if (!c->is_integer()) {
      return internal_error("power_of: a constant exponent is an integer");
    }
    const std::optional<std::uint64_t> k = c->numerator().as_natural_at_most(kMaxExponent);
    if (!k.has_value()) {
      return meter_of(ctx).over("math.exponent", "exponent", std::nullopt, kMaxExponent,
                                std::format("an exponent of {} is too large", c->text()));
    }
    if (c->is_zero()) {
      return monomial(Rational(1), {});
    }
    return monomial(Rational(1), {Factor{.symbol = param, .exponent = static_cast<std::uint32_t>(*k)}});
  }
  return monomial(Rational(1),
                  {power_factor(ctx, Symbol{.kind = SymbolKind::power, .name = ctx.data(param).name}, exponent)});
}

PolyId as_poly(Context &ctx, const CanonicalMonomial &m, Sort sort) {
  if (m.coefficient.is_zero()) {
    return zero(sort);
  }
  return intern_poly(ctx, {Term{.coefficient = m.coefficient, .monomial = m.monomial}}, sort);
}

// The one rule by which an index power b^x becomes a monomial: for a positive literal or a parameter base and an
// exponent in parameters decided nonnegative on the domain, the Laurent power, which agrees with the index power
// there; an expansion for a natural constant x if requested or compact; 1^x = 1; else the atom pow(b, x), 0 below
// 0 for a base other than ±1. Canonical forms split (-1)^x by x's terms first (Canonicalizer::sign_power).
std::expected<PolyId, Error> index_power_within(Context &ctx, PolyId b, PolyId x, Meter &meter, IndexPowers powers) {
  const std::optional<PowerBase> base = power_base_of(ctx, b);
  bool decided = false; // x >= 0 decided
  if (base.has_value() && is_exponent(ctx, x)) {
    MARBLE_ASSIGN_OR_RETURN(decided, proved_nonneg(ctx, x, meter));
  }
  if (decided) {
    if (const SymbolId *param = std::get_if<SymbolId>(&*base); param != nullptr) {
      MARBLE_TRY(power, power_of(ctx, *param, x, &meter));
      return as_poly(ctx, power, Sort::index);
    }
    // A base that cannot be split into primes within the budget stays opaque:
    // the power c^m cannot be created then, so pow(c, m) is still its one form.
    std::expected<PolyId, Error> power = literal_power(ctx, std::get<Integer>(*base), x, Sort::index, meter);
    if (power.has_value() || meter.exhausted()) {
      return power;
    }
  }
  if (meter.exhausted()) {
    return meter.work_refusal(std::format("deciding {} >= 0", ctx.text(x)));
  }
  if (ctx.constant_value(b) == Rational(1)) {
    return ctx.constant(Rational(1)); // 1^e = 1 for every e
  }
  const std::optional<Rational> k = ctx.constant_value(x);
  if (const std::optional<Rational> c = ctx.constant_value(b);
      c.has_value() && c->sign() < 0 && k.has_value() && k->sign() >= 0) {
    return constant_power(ctx, *c, x, Sort::index, meter); // (-c)^k = (-1)^k c^k, at a k of any size
  }
  const std::optional<std::uint64_t> natural =
      k.has_value() ? k->numerator().as_natural_at_most(kMaxExponent) : std::nullopt;
  if (natural.has_value()) {
    const auto exponent = static_cast<std::uint32_t>(*natural);
    if (powers == IndexPowers::compact) {
      return compact_power_within(ctx, b, exponent, meter);
    }
    std::expected<PolyId, Error> expanded = pow_within(ctx, b, exponent, meter);
    if (expanded.has_value() || meter.exhausted()) {
      return expanded;
    }
  }
  return opaque_symbol(ctx, OpaqueOp::pow, {b, x}, {});
}

std::expected<std::optional<PolyId>, Error> laurent_within(Context &ctx, PolyId b, PolyId x, Meter &meter) {
  const std::optional<PowerBase> base = power_base_of(ctx, b);
  if (!base.has_value() || !is_exponent(ctx, x)) {
    return std::nullopt;
  }
  std::expected<PolyId, Error> power = power_within(ctx, *base, x, meter);
  if (!power.has_value()) {
    return power.error().code == ErrorCode::domain ? std::expected<std::optional<PolyId>, Error>(std::nullopt)
                                                   : std::unexpected(std::move(power).error());
  }
  return *power;
}

std::expected<PolyId, Error> power_within(Context &ctx, const PowerBase &base, PolyId exponent, Meter &meter) {
  if (const Integer *literal = std::get_if<Integer>(&base); literal != nullptr && literal->sign() <= 0) {
    return fail(ErrorCode::misuse,
                std::format("a power's base is a positive integer or a parameter, not {}", literal->text()));
  }
  if (const SymbolId *param = std::get_if<SymbolId>(&base);
      param != nullptr && ctx.data(*param).kind != SymbolKind::param) {
    return fail(ErrorCode::misuse,
                std::format("a power's base is a positive integer or a parameter, not {}", ctx.text(*param)));
  }
  if (ctx.sort(exponent) != Sort::index) {
    return fail(ErrorCode::misuse,
                std::format("a type error: a power's exponent is an index value, not {}", ctx.text(exponent)));
  }
  if (!is_exponent(ctx, exponent)) {
    return fail(ErrorCode::misuse,
                std::format("a power's exponent is a polynomial in parameters with integer coefficients, not {}",
                            ctx.text(exponent)));
  }
  // A literal base gives powers of primes, Laurent powers defined for every integer exponent. A parameter's d^m is an
  // integer where m >= 0 is decided; else a Laurent power where d is nonzero on the domain, its minimum at least 1;
  // else refused, since d may be 0.
  if (const Integer *literal = std::get_if<Integer>(&base)) {
    return literal_power(ctx, *literal, exponent, Sort::scalar, meter);
  }
  MARBLE_TRY(natural, proved_nonneg(ctx, exponent, meter));
  const std::string &name = ctx.data(std::get<SymbolId>(base)).name;
  if (!natural && ctx.domain().minimum(name) < Integer(1)) {
    return refuse_undecided("math.undecided-exponent", std::format("cannot decide {} >= 0 on the domain {{{}}}",
                                                                   ctx.text(exponent), ctx.domain().text()));
  }
  MARBLE_TRY(power, power_of(ctx, base, exponent, &meter));
  return as_poly(ctx, power, natural ? Sort::index : Sort::scalar);
}

} // namespace marble::math::detail
