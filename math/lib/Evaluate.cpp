// evaluate: the exact value of a polynomial, with opaque symbols evaluated by the denotation. Binders are in Sums.cpp.

#include <format>

#include "Evaluator.h"
#include "Flint.h"
#include "marble/math/Denotation.h"

namespace marble::math {
namespace detail {

// Each product and sum charged before it is done, each power by its size (Cost.h); the terms summed in a balanced
// tree, since a sum of fractions one at a time costs the square of their number. A symbol's value is charged where it
// is computed (power, opaque), once: x^1 is that value, uncharged again.
std::expected<Rational, Error> Evaluator::poly(PolyId p) {
  return Traversal<std::expected<Rational, Error>>::run([&] { return polyFrame(p); });
}

Traversal<std::expected<Rational, Error>> Evaluator::polyFrame(PolyId p) {
  std::vector<Rational> values;
  for (const Term &term : ctx_.terms(p)) {
    Rational product = term.coefficient;
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      MARBLE_CO_TRY(value, (co_await visit(&Evaluator::symbolFrame, this, factor.symbol)));
      // A power is bounded by the bits budget (pow refuses past it), and charged by the size it has; x^1 is x.
      std::optional<Rational> power;
      if (factor.exponent != 1) {
        MARBLE_CO_ASSIGN_OR_RETURN(power, recorded_on(meter_, pow(value, factor.exponent, meter_.budget())));
        MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(power_ops(*power), "a value"));
      }
      const Rational &x = power.has_value() ? *power : value;
      MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(product_ops(product, x), "a value"));
      product *= x;
      MARBLE_CO_RETURN_IF_ERROR(within_bits(product));
    }
    values.push_back(std::move(product));
  }
  co_return balanced_sum(std::move(values), &meter_);
}

Traversal<std::expected<Integer, Error>> Evaluator::integerFrame(PolyId p) {
  MARBLE_CO_TRY(value, (co_await visit(&Evaluator::polyFrame, this, p)));
  if (!value.is_integer()) {
    co_return fail(ErrorCode::misuse, std::format("an Index operation's argument {} has the value {}, not an integer",
                                                  ctx_.text(p), value.text()));
  }
  co_return value.numerator();
}

Traversal<std::expected<Rational, Error>> Evaluator::symbolFrame(SymbolId s) {
  const bool cacheable = ctx_.store().symbols[s.value()].free_bound == 0;
  if (cacheable) {
    if (const auto found = cache_.find(s.value()); found != cache_.end()) {
      co_return found->second;
    }
  }
  std::expected<Rational, Error> value = (co_await visit(&Evaluator::computeFrame, this, s));
  if (value.has_value() && cacheable) {
    cache_.emplace(s.value(), *value);
  }
  co_return value;
}

std::expected<Rational, Error> Evaluator::given(SymbolId s) {
  if (const Integer *value = values_ ? values_->find(s) : nullptr) {
    return Rational(*value);
  }
  return fail(ErrorCode::misuse, std::format("no value for {}", ctx_.text(s)));
}

Traversal<std::expected<Rational, Error>> Evaluator::computeFrame(SymbolId s) {
  const Symbol &data = ctx_.data(s);
  switch (data.kind) {
  case SymbolKind::param: { // checked against the domain, which canonical forms assume: on n >= 1,
                            // shl(1, n - 1) is 2^(n - 1), which is 1/2 at n = 0
    const Integer least = ctx_.domain().minimum(data.name);
    if (!values_) {
      co_return Rational(least);
    }
    std::expected<Rational, Error> value = given(s);
    if (value.has_value() && *value < Rational(least)) {
      co_return fail(ErrorCode::domain,
                     std::format("{} is at least {} on the domain, not {}", data.name, least.text(), value->text()));
    }
    co_return value;
  }
  case SymbolKind::var:
    co_return variable(s, data);
  case SymbolKind::power:
    co_return (co_await visit(&Evaluator::powerFrame, this, data));
  case SymbolKind::opaque:
    co_return (co_await visit(&Evaluator::opaqueFrame, this, data));
  }
  co_return internal_error("evaluate: a symbol kind"); // a value that is not an enumerator
}

std::expected<Rational, Error> Evaluator::variable(SymbolId s, const Symbol &data) {
  const std::uint32_t index = ctx_.store().symbols[s.value()].free_bound;
  if (index == 0) { // a natural, which canonical forms take as given
    std::expected<Rational, Error> value = given(s);
    if (value.has_value() && value->sign() < 0) {
      return fail(ErrorCode::domain, std::format("{} is a natural number, not {}", ctx_.text(s), value->text()));
    }
    return value;
  }
  if (index > binders_.size()) {
    return fail(ErrorCode::misuse, std::format("the bound variable {} is outside its binder", ctx_.text(s)));
  }
  const Level &level = binders_[binders_.size() - index];
  if (level.first_slot.has_value()) {
    return internal_error("evaluate: a variable summed in closed form, read as a number");
  }
  const std::optional<std::size_t> at = component(data, level.tuple.size());
  if (!at.has_value()) {
    return fail(ErrorCode::misuse, std::format("{} is not a component of its binder's variable", ctx_.text(s)));
  }
  return Rational(level.tuple[*at]);
}

std::optional<std::size_t> component(const Symbol &data, std::size_t width) {
  if (data.path.empty() && width == 1) {
    return 0;
  }
  if (data.path.size() == 1 && data.path[0] >= 1 && data.path[0] <= width) {
    return data.path[0] - 1;
  }
  return std::nullopt;
}

std::expected<void, Error> Evaluator::within_bits(const Rational &v) {
  if (v.numerator_bits() + v.denominator_bits() > meter_.budget().number_bits) {
    return meter_.over("math.value-bits", knobName(Knob::number_bits), v.numerator_bits() + v.denominator_bits(),
                       meter_.budget().number_bits,
                       std::format("a value has more than {} bits (the budget)", meter_.budget().number_bits));
  }
  return {};
}

Traversal<std::expected<Rational, Error>> Evaluator::powerFrame(const Symbol &data) {
  Integer base = data.prime;
  if (!data.name.empty()) {
    const std::optional<SymbolId> param =
        detail::find_symbol(ctx_, Symbol{.kind = SymbolKind::param, .name = data.name});
    if (!param.has_value()) {
      co_return fail(ErrorCode::misuse, std::format("no value for {}", data.name));
    }
    MARBLE_CO_TRY(value,
                  (co_await visit(&Evaluator::symbolFrame, this, *param))); // in the domain, as every parameter's value
    base = value.numerator();
  }
  MARBLE_CO_TRY(exponent, (co_await visit(&Evaluator::integerFrame, this, data.args.front())));
  // A Laurent power, 1/c^-m for m < 0 (a parameter's where it is nonzero on the domain), bounded by the bits budget and
  // charged by its size.
  if (base.is_zero() && exponent.sign() < 0) {
    co_return fail(ErrorCode::misuse,
                   std::format("{}^{} at {} = 0 is not defined", data.name, exponent.text(), data.name));
  }
  co_return laurent_power(base, exponent, meter_);
}

Traversal<std::expected<Rational, Error>> Evaluator::opaqueFrame(const Symbol &data) {
  if (!has_value(data.op)) {
    co_return fail(ErrorCode::misuse,
                   std::format("{} is a scalar operation, with no value to evaluate", name(data.op)));
  }
  if (is_binder(data.op)) {
    co_return (co_await visit(&Evaluator::binderFrame, this, data));
  }
  if (data.op == OpaqueOp::spow) { // s^e: 1/s^-e below 0, and 1/0 = 0; for e = p/q no integer, the principal
                                   // power, a rational where s >= 0 is a q-th power, 0 at s = 0
    MARBLE_CO_TRY(base, (co_await visit(&Evaluator::polyFrame, this, data.args[0])));
    MARBLE_CO_TRY(power, (co_await visit(&Evaluator::polyFrame, this, data.args[1])));
    const Integer exponent = power.numerator();
    Rational root = base;
    if (!power.is_integer()) {
      if (base.is_zero()) {
        co_return Rational(0);
      }
      MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(power_ops(base), "a root"));
      const std::optional<Integer> top =
          base.sign() > 0 ? exact_root(base.numerator(), power.denominator()) : std::nullopt;
      const std::optional<Integer> bottom = top ? exact_root(base.denominator(), power.denominator()) : std::nullopt;
      if (!bottom.has_value()) {
        co_return fail(ErrorCode::misuse, std::format("{}^({}) is no rational number", base.text(), power.text()));
      }
      root = *Rational::fraction(*top, *bottom);
    }
    if (root.is_zero() && exponent.sign() < 0) {
      co_return Rational(0);
    }
    MARBLE_CO_TRY(numerator, laurent_power(root.numerator(), exponent, meter_));
    MARBLE_CO_TRY(denominator, laurent_power(root.denominator(), -exponent, meter_));
    co_return numerator *denominator;
  }
  if (data.op == OpaqueOp::floor) { // floor(Re x), of a rational value
    MARBLE_CO_TRY(x, (co_await visit(&Evaluator::polyFrame, this, data.args[0])));
    co_return Rational(floor(x));
  }
  if (data.op == OpaqueOp::eq || data.op == OpaqueOp::lt) { // the brackets [d = 0] and [d < 0], exact
    MARBLE_CO_TRY(d, (co_await visit(&Evaluator::polyFrame, this, data.args[0])));
    co_return Rational((data.op == OpaqueOp::eq ? d.is_zero() : d.sign() < 0) ? 1 : 0);
  }
  if (data.op == OpaqueOp::inv) { // 1/s, with 1/0 = 0
    MARBLE_CO_TRY(s, (co_await visit(&Evaluator::polyFrame, this, data.args[0])));
    co_return s.is_zero() ? Rational(0) : *divide(Rational(1), s);
  }
  std::vector<Integer> args;
  for (const PolyId arg : data.args) {
    MARBLE_CO_TRY(value, (co_await visit(&Evaluator::integerFrame, this, arg)));
    args.push_back(value);
  }
  if (data.op == OpaqueOp::lookup) {
    if (lookup_.empty()) {
      co_return fail(ErrorCode::misuse, std::format("lookup[{}] needs a table callback", data.name));
    }
    co_return lookup_(data.name, args);
  }
  MARBLE_CO_TRY(value, denote(data.op, args, meter_));
  co_return Rational(value);
}

} // namespace detail

std::expected<Rational, Error> Context::evaluate(PolyId p, const Assignment &values, TableLookup lookup) const {
  return detail::metered(*this, [&]() -> std::expected<Rational, Error> {
    detail::Evaluator evaluator(this, &values, lookup, &detail::meter_of(*this));
    return evaluator.poly(p);
  });
}

} // namespace marble::math
