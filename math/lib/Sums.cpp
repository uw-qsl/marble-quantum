// Evaluates binders. An isum is summed in closed form where it can be (Evaluator.h), so a sum over Range(2^n) costs a
// polynomial in n, not 2^n steps; otherwise, and always for iprod, the body is evaluated at every tuple within
// Budget::compilation_steps. (An iprod's value has about E times its body's bits, so no closed form would help it.) The
// open evaluation here writes a body as a polynomial in the summed variables, which power sums then sum.

#include <algorithm>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include "Evaluator.h"

namespace marble::math::detail {

Traversal<std::expected<Rational, Error>> Evaluator::binderFrame(const Symbol &data) {
  if (data.op == OpaqueOp::isum) {
    MARBLE_CO_TRY(closed, (co_await visit(&Evaluator::closedSumFrame, this, data)));
    if (closed.has_value()) {
      if (const std::optional<Rational> value = closed->constant(); value.has_value()) {
        co_return *value;
      }
      co_return internal_error("evaluate: a closed-form sum depends on a variable outside it");
    }
    MARBLE_CO_TRY(over_polytopes, (co_await visit(&Evaluator::polytopeSumFrame, this, data)));
    if (over_polytopes.has_value()) {
      co_return *over_polytopes;
    }
  }
  co_return (co_await visit(&Evaluator::iterateFrame, this, data));
}

// The body at every tuple of the product of ranges 0..extent-1, in lexicographic order, the last component fastest.
Traversal<std::expected<Rational, Error>> Evaluator::iterateFrame(const Symbol &data) {
  const bool sum = data.op == OpaqueOp::isum;
  std::vector<Integer> extents;
  for (std::size_t i = 0; i + 1 < data.args.size(); ++i) {
    MARBLE_CO_TRY(extent, (co_await visit(&Evaluator::integerFrame, this, data.args[i])));
    if (extent.sign() <= 0) {
      co_return Rational(sum ? 0 : 1); // an empty range
    }
    extents.push_back(extent);
  }
  // the tuples, a count that never wraps (three extents of 10^7 make 10^21, past 64 bits, and a wrapped count would sum
  // the wrong number of terms), within the work budget; past it, the refusal names the count of every extent's tuples,
  // which past the work setting's maximum says that no setting suffices
  SaturatingCount tuples(1);
  for (const Integer &extent : extents) {
    tuples = tuples * count_of(extent);
  }
  const std::optional<std::uint64_t> within = tuples.atMost(meter_.stepsAllowed());
  if (!within.has_value()) {
    const std::string values =
        extents.size() == 1 ? extents.front().text() : tuples.decimal().value_or("2^128 or more");
    co_return meter_.over(
        "math.sum-values", meter_.stepsName(), tuples, meter_.stepsAllowed(),
        std::format("{} over {} values exceeds the budget{}", name(data.op), values,
                    sum ? ": its body is not a polynomial in its variable, so it has no closed form" : ""));
  }
  const std::uint64_t count = *within;
  MARBLE_CO_RETURN_IF_ERROR(meter_.spend(count, name(data.op)));
  Rational acc(sum ? 0 : 1);
  std::vector<Integer> tuple(extents.size(), Integer(0));
  for (std::uint64_t n = 0; n < count; ++n) {
    binders_.push_back(Level{.tuple = tuple});
    std::expected<Rational, Error> value = (co_await visit(&Evaluator::polyFrame, this, data.args.back()));
    binders_.pop_back();
    if (!value.has_value()) {
      co_return value;
    }
    // each step is charged by its operands' sizes and kept within the bits budget: an iprod's accumulator grows with
    // its factors, so a flat charge of m steps would hide work quadratic in m
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(sum ? sum_ops(acc, *value) : product_ops(acc, *value), name(data.op)));
    acc = sum ? acc + *value : acc * *value;
    MARBLE_CO_RETURN_IF_ERROR(within_bits(acc));
    for (std::size_t i = tuple.size(); i-- > 0;) {
      tuple[i] += Integer(1);
      if (tuple[i] < extents[i]) {
        break;
      }
      tuple[i] = Integer(0);
    }
  }
  co_return acc;
}

// Whether p reads a variable summed in closed form. `inside` counts the binders between the evaluation point and p,
// whose variables p may read freely. The stored free_bound (the largest free index) can only rule a symbol out: $2
// alone reads the second binder out, not the first.
Traversal<bool> Evaluator::readsOpenPolyFrame(PolyId p, std::uint32_t inside) const {
  if (ctx_.store().polys[p.value()].free_bound <= inside) {
    co_return false;
  }
  for (const Term &term : ctx_.terms(p)) {
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      if ((co_await visit(&Evaluator::readsOpenSymbolFrame, this, factor.symbol, inside))) {
        co_return true;
      }
    }
  }
  co_return false;
}

Traversal<bool> Evaluator::readsOpenSymbolFrame(SymbolId s, std::uint32_t inside) const {
  const std::uint32_t free = ctx_.store().symbols[s.value()].free_bound;
  if (free <= inside) {
    co_return false;
  }
  const Symbol &data = ctx_.data(s);
  if (data.kind == SymbolKind::var) {
    const std::uint32_t level = free - inside; // the binder it reads, counted out from the evaluation point
    co_return level <= binders_.size() && binders_[binders_.size() - level].first_slot.has_value();
  }
  const bool binder = data.kind == SymbolKind::opaque && is_binder(data.op);
  for (std::size_t i = 0; i < data.args.size(); ++i) {
    if ((co_await visit(&Evaluator::readsOpenPolyFrame, this, data.args[i],
                        inside + (binder && i + 1 == data.args.size() ? 1 : 0)))) {
      co_return true;
    }
  }
  co_return false;
}

Traversal<std::expected<std::optional<OpenPoly>, Error>> Evaluator::openFrame(PolyId p) {
  if (!(co_await visit(&Evaluator::readsOpenPolyFrame, this, p, 0))) {
    MARBLE_CO_TRY(value, (co_await visit(&Evaluator::polyFrame, this, p)));
    co_return OpenPoly(value);
  }
  OpenPoly out;
  for (const Term &term : ctx_.terms(p)) {
    MARBLE_CO_TRY(value, (co_await visit(&Evaluator::openTermFrame, this, term)));
    if (!value.has_value()) {
      co_return std::nullopt;
    }
    out += *value;
  }
  co_return out;
}

Traversal<std::expected<std::optional<OpenPoly>, Error>> Evaluator::openTermFrame(const Term &term) {
  OpenPoly product(term.coefficient);
  for (const Factor &factor : ctx_.factors(term.monomial)) {
    OpenPoly power_of_factor;
    if ((co_await visit(&Evaluator::readsOpenSymbolFrame, this, factor.symbol, 0))) {
      MARBLE_CO_TRY(base, (co_await visit(&Evaluator::openSymbolFrame, this, factor.symbol)));
      if (!base.has_value()) {
        co_return std::nullopt;
      }
      MARBLE_CO_ASSIGN_OR_RETURN(power_of_factor, raise(*base, factor.exponent, meter_));
    } else {
      MARBLE_CO_TRY(value, (co_await visit(&Evaluator::symbolFrame, this, factor.symbol)));
      MARBLE_CO_TRY(raised_value, recorded_on(meter_, pow(value, factor.exponent, meter_.budget())));
      power_of_factor = OpenPoly(raised_value);
    }
    MARBLE_CO_ASSIGN_OR_RETURN(product, multiply(product, power_of_factor, meter_));
  }
  for (const auto &[exponents, coefficient] : product.terms()) {
    if (coefficient.numerator_bits() + coefficient.denominator_bits() > meter_.budget().number_bits) {
      co_return meter_.over("math.value-bits", knobName(Knob::number_bits),
                            coefficient.numerator_bits() + coefficient.denominator_bits(), meter_.budget().number_bits,
                            std::format("a value has more than {} bits (the budget)", meter_.budget().number_bits));
    }
  }
  co_return product;
}

Traversal<std::expected<std::optional<OpenPoly>, Error>> Evaluator::openSymbolFrame(SymbolId s) {
  const Symbol &data = ctx_.data(s);
  if (data.kind == SymbolKind::opaque) {
    switch (data.op) {
    case OpaqueOp::isum:
      co_return (co_await visit(&Evaluator::closedSumFrame, this, data));
    case OpaqueOp::mod:
    case OpaqueOp::div:
    case OpaqueOp::shr:
    case OpaqueOp::shl:
    case OpaqueOp::xor_:
    case OpaqueOp::and_:
    case OpaqueOp::parity:
    case OpaqueOp::floor:
    case OpaqueOp::pow:
    case OpaqueOp::lookup:
    case OpaqueOp::iprod:
    case OpaqueOp::value:
    case OpaqueOp::im:
    case OpaqueOp::pi:
    case OpaqueOp::exp:
    case OpaqueOp::log:
    case OpaqueOp::sqrt:
    case OpaqueOp::conj:
    case OpaqueOp::inv:
    case OpaqueOp::eq:
    case OpaqueOp::lt:
    case OpaqueOp::slookup:
    case OpaqueOp::spow:
      co_return std::nullopt; // of a summed variable: not a polynomial (floors go over polytopes, Lowering.cpp)
    }
    co_return internal_error("evaluate: an opaque operation"); // a value outside the enumeration
  }
  const std::uint32_t index = ctx_.store().symbols[s.value()].free_bound;
  if (data.kind != SymbolKind::var || index == 0 || index > binders_.size()) {
    co_return internal_error("evaluate: only variables and binders depend on a summed variable");
  }
  const Level &level = binders_[binders_.size() - index];
  if (!level.first_slot.has_value()) {
    co_return internal_error("evaluate: an iterated variable, read as open");
  }
  const std::optional<std::size_t> at = component(data, level.width);
  if (!at.has_value()) {
    co_return fail(ErrorCode::misuse, std::format("{} is not a component of its binder's variable", ctx_.text(s)));
  }
  co_return OpenPoly::slot(*level.first_slot + *at);
}

} // namespace marble::math::detail
