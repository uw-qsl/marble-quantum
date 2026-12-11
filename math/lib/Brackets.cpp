// The brackets' canonical forms (Canonical.h): [a = b] and [a < b] are decided where a - b is constant or range
// analysis proves its sign under the scope, and are otherwise the atoms eq(d) and lt(d) of d = a - b, normalized so
// equal brackets get equal forms. An index operation that range analysis proves is one value becomes that value.

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "IntegerTerms.h"
#include "Monomials.h"
#include "Predicates.h"
#include "marble/math/Faults.h"

namespace marble::math::detail {

namespace {

// A named axis can take every integer in its extent at the parameter minima. If both
// outcomes occur there, range analysis cannot make this comparison a constant.
std::expected<bool, Error> compares_both_ways(const Context &ctx, const Scope &scope, PolyId left, PolyId right,
                                              bool equality, Meter &meter) {
  if (!ctx.domain().constraints().empty() || !ctx.is_integral(left) || !ctx.is_integral(right)) {
    return false;
  }
  using Bounds = std::pair<Rational, Rational>;
  const auto named_axis = [&](PolyId value) -> const Symbol * {
    if (const auto symbol = ctx.as_symbol(value);
        symbol && ctx.data(*symbol).kind == SymbolKind::var && ctx.store().symbols[symbol->value()].free_bound == 0) {
      return &ctx.data(*symbol);
    }
    return nullptr;
  };
  const auto *left_axis = named_axis(left);
  const auto *right_axis = named_axis(right);
  if (!left_axis && !right_axis) {
    return false;
  }
  const auto bounds = [&](PolyId value, const Symbol *axis) -> std::expected<std::optional<Bounds>, Error> {
    if (!axis) {
      MARBLE_TRY(at, affine_at_minima(ctx, value, meter));
      return at ? std::optional(Bounds{at->value, at->value}) : std::nullopt;
    }
    const Scope::Variable *named = scope.find(axis->name);
    if (named == nullptr || !path_names_component(axis->path, named->extents.size())) {
      return std::nullopt;
    }
    const PolyId extent = named->extents[axis->path.empty() ? 0 : axis->path.front() - 1];
    MARBLE_TRY(at, affine_at_minima(ctx, extent, meter));
    if (!at || at->value < Rational(1) || !at->value.is_integer()) {
      return std::nullopt;
    }
    return Bounds{Rational(0), at->value - Rational(1)};
  };
  MARBLE_TRY(a, bounds(left, left_axis));
  MARBLE_TRY(b, bounds(right, right_axis));
  if (!a || !b) {
    return false;
  }
  if (equality) {
    return (a->first <= b->second && b->first <= a->second) && (a->first != b->second || b->first != a->second);
  }
  return a->first < b->second && b->first <= a->second;
}

} // namespace

Canonicalizer::Step<std::variant<PolyId, bool>> Canonicalizer::gap(ExprId a, ExprId b, FormulaOp bracket) {
  const bool equality = bracket == FormulaOp::eq;
  MARBLE_CO_TRY(x, (co_await form_of(a)));
  MARBLE_CO_TRY(y, (co_await form_of(b)));
  MARBLE_CO_TRY(written_d, difference(x, y));
  PolyId d = written_d;
  if (ctx_.sort(d) == Sort::scalar) { // of numbers: an integer's, with its sign, where d is a fraction over a constant
    MARBLE_CO_TRY(over, over_constant(ctx_, d, meter_));
    if (over.has_value()) {
      d = over->numerator;
    }
  }
  if (const std::optional<Rational> c = ctx_.constant_value(d); c.has_value()) {
    co_return equality ? c->is_zero() : c->sign() < 0;
  }
  if (ctx_.sort(d) == Sort::index && !fault_on(Fault::coeff_sign)) {
    if (!scope_id_) {
      co_return std::unexpected(scope_id_.error());
    }
    MARBLE_CO_TRY(mixed, compares_both_ways(ctx_, ctx_.store().scopes[*scope_id_].scope, x, y, equality, meter_));
    if (mixed) {
      co_return d;
    }
  }
  // Range analysis reads index formulas: a - b itself, or, for numbers whose d was made an integer, d (L (a - b) for
  // the fraction's denominator L >= 1, so [-3/2 < i] is decided as [-3 < 2 i] is).
  ExprId written;
  if (sort(formulas_, a) == Sort::index && sort(formulas_, b) == Sort::index) {
    MARBLE_CO_ASSIGN_OR_RETURN(written, formula(formulas_, Formula{.op = FormulaOp::sub, .args = {a, b}}));
  } else if (ctx_.sort(d) == Sort::index) {
    std::expected<ExprId, Error> back = formula_of(ctx_, formulas_, d, ctx_.budget());
    if (!back.has_value()) {
      co_return back.error().code == ErrorCode::budget_exceeded ? std::unexpected(back.error())
                                                                : std::expected<std::variant<PolyId, bool>, Error>(d);
    }
    written = *back;
  } else {
    co_return d;
  }
  MARBLE_CO_TRY(range, (co_await ranges_.range_of(written)));
  if (range.has_value()) {
    const PolyId one = ctx_.constant(Rational(1));
    MARBLE_CO_TRY(above, sub_within(ctx_, range->lo, one, &meter_));
    if (ranges_.nonneg(above) == Tri::true_) { // integers: a - b >= 1
      co_return false;
    }
    MARBLE_CO_TRY(minus_hi, scale(ctx_, range->hi, Rational(-1), &meter_));
    MARBLE_CO_TRY(below, sub_within(ctx_, minus_hi, one, &meter_));
    if (ranges_.nonneg(below) == Tri::true_) { // a - b <= -1
      co_return !equality;
    }
    if (!equality && ranges_.nonneg(range->lo) == Tri::true_) { // a - b >= 0, and may be 0
      co_return false;
    }
  }
  if (equality) { // where its range holds 0: a - b is no multiple of a divisor its other terms share
    MARBLE_CO_TRY(apart, apart_by_a_divisor(d));
    if (apart) {
      co_return false;
    }
  }
  co_return d;
}

// d != 0 at every point of the scope, by a divisor: d = c + g q for a constant c != 0 and integers g and q at every
// point, so d = 0 only where g divides c. The terms of d other than c share g = k s: k the gcd of their coefficients,
// s a symbol each of them holds (or 1). g does not divide c where k does not, where k s >= |c| + 1 is decided (then
// 0 < |c| < g), and where s is a prime's power that holds the prime more often than c does. Example:
// [(x + 1) mod N = x], whose difference is N ((x + 1) div N) - 1, is 0 where N >= 2, and
// [(x + c) mod N = (x - c) mod N] where N > 2 c > 0. Only for an index d with integer coefficients, each symbol of
// its terms an integer (a parameter, a variable, an index operation, a prime's power whose exponent is decided
// >= 0). Work: the terms' factors once, and one decision per shared symbol.
std::expected<bool, Error> Canonicalizer::apart_by_a_divisor(PolyId d) {
  if (ctx_.sort(d) != Sort::index || !ctx_.is_integral(d)) {
    return false;
  }
  Integer constant;
  Integer content;
  std::vector<SymbolId> shared;
  std::vector<PolyId> exponents;
  bool first = true;
  for (const Term &term : ctx_.terms(d)) {
    const std::span<const Factor> factors = ctx_.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(1) + SaturatingCount(factors.size()), "a canonical form"));
    if (factors.empty()) {
      constant = term.coefficient.numerator();
      continue;
    }
    content = gcd(content, term.coefficient.numerator());
    for (const Factor &factor : factors) {
      const Symbol &symbol = ctx_.data(factor.symbol);
      if (symbol.kind == SymbolKind::power) {
        exponents.push_back(symbol.args.front()); // decided below: a decision grows the store the symbol is read from
      } else if (symbol.kind == SymbolKind::opaque && is_scalar(symbol.op)) {
        return false;
      }
    }
    if (first) {
      for (const Factor &factor : factors) {
        shared.push_back(factor.symbol);
      }
      first = false;
    } else {
      std::erase_if(shared, [&](SymbolId held) {
        return std::ranges::none_of(factors, [&](const Factor &factor) { return factor.symbol == held; });
      });
    }
  }
  if (constant.is_zero() || first) {
    return false;
  }
  for (const PolyId exponent : exponents) {
    if (ranges_.nonneg(exponent) != Tri::true_) {
      return false;
    }
  }
  if (!divides(content, constant)) {
    return true;
  }
  const PolyId past = ctx_.constant(Rational(abs(constant) + Integer(1)), Sort::index);
  for (const SymbolId shared_symbol : shared) {
    const Symbol symbol = ctx_.data(shared_symbol); // a copy: the decisions below grow the store
    if (symbol.kind == SymbolKind::power && symbol.name.empty()) {
      // A prime's power p^e: p^(e + v(k)) divides g, and no power of p above p^v(c) divides c (v a number's exponent
      // of p), so e + v(k) >= v(c) + 1 decides it: 2^n does not divide 3 for n >= 1, although 2^n >= 4 is not known.
      MARBLE_RETURN_IF_ERROR(
          meter_.spend_ops(SaturatingCount(constant.bits()) + SaturatingCount(content.bits()), "a canonical form"));
      const auto exponent_of = [&](Integer value) {
        std::int64_t exponent = 0;
        for (; divides(symbol.prime, value); ++exponent) {
          value = divexact(value, symbol.prime);
        }
        return exponent;
      };
      const PolyId needed = ctx_.constant(Rational(exponent_of(constant) + 1 - exponent_of(content)), Sort::index);
      MARBLE_TRY(room, sub_within(ctx_, symbol.args.front(), needed, &meter_));
      if (ranges_.nonneg(room) == Tri::true_) {
        return true;
      }
      continue;
    }
    MARBLE_TRY(divisor, scale(ctx_, ctx_.symbol(shared_symbol), Rational(abs(content)), &meter_));
    MARBLE_TRY(above, sub_within(ctx_, divisor, past, &meter_));
    if (ranges_.nonneg(above) == Tri::true_) {
      return true;
    }
  }
  return false;
}

// sign * d over its content: integer coefficients, so an index d stays index (an integer at every point), where the
// joint rule would make a division by the content scalar. An index d's content is its integer form's (integer_terms):
// over integer atoms, integer coefficients make an integer; the stored ones would not, since a prime's power can be a
// fraction where its coefficient makes the term an integer (2 * 2^(mn - m - n) + 2 over 2 is 1.5 at n = m = 1).
// An index d with no integer form keeps its coefficients.
std::expected<PolyId, Error> Canonicalizer::over_content(PolyId d, const Rational &sign) {
  Rational content = ctx_.content(d);
  if (ctx_.sort(d) == Sort::index) {
    MARBLE_TRY(integers, integer_terms(ctx_, ctx_.terms(d), meter_));
    if (!integers.has_value()) {
      return scale(ctx_, d, sign, &meter_);
    }
    Integer numerators;
    Integer denominators(1);
    for (const IntegerTerm &term : *integers) {
      numerators = gcd(numerators, term.coefficient.numerator());
      denominators = lcm(denominators, term.coefficient.denominator());
    }
    content = *Rational::fraction(numerators, denominators);
  }
  MARBLE_TRY(scaled, scale(ctx_, d, *divide(sign, content), &meter_));
  if (ctx_.sort(d) == Sort::scalar || ctx_.sort(scaled) == Sort::index) {
    return scaled;
  }
  std::expected<PolyId, Error> indexed = index_form(ctx_, ctx_.terms(scaled), meter_);
  if (!indexed.has_value() && indexed.error().code == ErrorCode::domain) {
    return scale(ctx_, d, sign, &meter_); // a power's exponent not decided >= 0 over the content: d keeps it
  }
  return indexed;
}

// [a = b]: the product of its components' for tuples (the tuple law); else eq(d) over d's content, with a positive
// leading coefficient ([d = 0] = [-d / c = 0]).
Canonicalizer::Step<PolyId> Canonicalizer::equality(ExprId a, ExprId b) {
  if (sort(formulas_, a) == Sort::tuple) {
    PolyId out = ctx_.constant(Rational(1));
    for (std::size_t i = 0; i < node(formulas_, a).args.size(); ++i) {
      MARBLE_CO_TRY(component, (co_await visit(&Canonicalizer::equality, this, node(formulas_, a).args[i],
                                               node(formulas_, b).args[i])));
      MARBLE_CO_ASSIGN_OR_RETURN(out, product(out, component));
    }
    co_return out;
  }
  MARBLE_CO_TRY(g, (co_await visit(&Canonicalizer::gap, this, a, b, FormulaOp::eq)));
  if (const bool *decided = std::get_if<bool>(&g); decided != nullptr) {
    co_return ctx_.constant(Rational(*decided ? 1 : 0));
  }
  co_return zero_bracket(std::get<PolyId>(g));
}

std::expected<PolyId, Error> Canonicalizer::zero_bracket(PolyId d) {
  if (const std::optional<Rational> c = ctx_.constant_value(d); c.has_value()) {
    return ctx_.constant(Rational(c->is_zero() ? 1 : 0));
  }
  const Rational lead = ctx_.terms(d).front().coefficient;
  MARBLE_TRY(normal, over_content(d, Rational(lead.sign())));
  const std::array parts = {normal};
  return opaque(OpaqueOp::eq, parts);
}

// [a < b]: lt(d) of d = a - b, an integer polynomial, over its content, with a positive leading coefficient:
// [d < 0] = 1 - [-d - 1 < 0] when it is negative. A d of numbers that is no fraction over a constant (gap) keeps its
// sign: [Re d < 0] over its content.
Canonicalizer::Step<PolyId> Canonicalizer::less(ExprId a, ExprId b) {
  MARBLE_CO_TRY(g, (co_await visit(&Canonicalizer::gap, this, a, b, FormulaOp::lt)));
  if (const bool *decided = std::get_if<bool>(&g); decided != nullptr) {
    co_return ctx_.constant(Rational(*decided ? 1 : 0));
  }
  const PolyId d = std::get<PolyId>(g);
  MARBLE_CO_TRY(normal, over_content(d, Rational(1)));
  // [d < 0] = 1 - [-d - 1 < 0] holds only for an integer d (an index value). For a number it fails even with integer
  // coefficients (c - 2 at c = 3/2), so such a d keeps its sign.
  if (ctx_.sort(d) != Sort::index || !ctx_.is_integral(d) || ctx_.terms(normal).front().coefficient.sign() > 0) {
    const std::array parts = {normal};
    co_return opaque(OpaqueOp::lt, parts);
  }
  MARBLE_CO_TRY(minus, scale(ctx_, normal, Rational(-1), &meter_));
  MARBLE_CO_TRY(minus_one, sub_within(ctx_, minus, ctx_.constant(Rational(1)), &meter_));
  MARBLE_CO_TRY(flipped, over_content(minus_one, Rational(1)));
  const std::array parts = {flipped};
  MARBLE_CO_TRY(bracket, opaque(OpaqueOp::lt, parts));
  co_return difference(ctx_.constant(Rational(1)), bracket);
}

// One-value parts: an index atom whose range on the scope is one value (v3 div N on Range N) becomes that value, just
// as a bracket that range analysis decides does, so index-map extraction never takes it for a part. It depends on
// the canonical form alone (the atom written back as a formula by formula_of, then its range taken), so equal
// arguments give equal forms however the formulas were written. *Proof:* its range is [v, v] at every point of the
// scope, so it is v there, and canonical forms are memoized per scope. Only an opaque index atom (div, and, the
// shifts, parity, lookups, index powers) that reads a free variable and no bound one qualifies: a polynomial's range
// is its own form's, and parameters alone are their own value.
Canonicalizer::Step<std::optional<PolyId>> Canonicalizer::range_of_one_value(ExprId written) {
  MARBLE_CO_TRY(range, (co_await ranges_.range_of(written)));
  if (!range || range->lo != range->hi) {
    co_return std::nullopt;
  }
  co_return range->lo;
}

} // namespace marble::math::detail
