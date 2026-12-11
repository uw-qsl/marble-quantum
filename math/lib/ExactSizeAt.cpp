// A size at a target kept symbolic (ExactExpr.h, size_at): the polynomial of a register's size, its parameters given,
// as exact operations, so that 2^n at n = 2^100 is a power kept open (ExactExprs::pow) where Context::evaluate would
// expand it past the bits budget. It reads the polynomial's parameters, Laurent powers, index powers' natural powers
// and the integer operations mod, div and the shifts; any other symbol is left to the evaluator.

#include "marble/math/TraversalFrame.h"

#include <array>
#include <limits>
#include <set>

#include "ExactDecider.h"
#include "Store.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {

std::expected<XId, Error> ExactExprs::size_at(PolyId p, const Assignment &params, Powers powers) {
  // whether a sum's body binds a sum of its own, whose index 1 is not the outer one's
  const auto binds = [&](PolyId body) {
    std::vector<PolyId> pending{body};
    std::set<std::uint32_t> seen;
    while (!pending.empty()) {
      const PolyId q = pending.back();
      pending.pop_back();
      if (!seen.insert(q.value()).second) {
        continue;
      }
      for (const Term &term : ctx_.terms(q)) {
        for (const Factor &factor : ctx_.factors(term.monomial)) {
          const Symbol &s = ctx_.data(factor.symbol);
          if (s.kind == SymbolKind::opaque && is_binder(s.op)) {
            return true;
          }
          pending.insert(pending.end(), s.args.begin(), s.args.end());
        }
      }
    }
    return false;
  };
  // w / b^k for w a sum of integer multiples of b^e, e ≥ k, b an integer: each power lowered by k, as a multiple of a
  // number is divided ((2^(3N) − 2^N) / 2^N is 2^(2N) − 1, no quotient left for a sign to read)
  const auto lowered = [&](XId w, XId over) -> std::optional<XId> {
    const Node &m = node(over);
    const std::optional<Rational> base = m.op == XOp::pow ? rational(m.args[0]) : std::nullopt;
    const std::optional<Rational> k = m.op == XOp::pow ? rational(m.args[1]) : std::nullopt;
    if (!base || !base->is_integer() || !(Rational(1) < *base) || !k || !k->is_integer() || k->sign() <= 0) {
      return std::nullopt;
    }
    const XId b = m.args[0]; // copies: building makes nodes
    const std::vector<XId> terms = node(w).op == XOp::add ? node(w).args : std::vector<XId>{w};
    std::vector<std::pair<XId, Rational>> scaled; // c and e of each term c·b^e
    for (const XId t : terms) {
      const Node &n = node(t);
      const std::optional<Rational> c = n.op == XOp::mul && n.args.size() == 2 ? rational(n.args[0]) : std::nullopt;
      const bool times = c && c->is_integer();
      const XId f = times ? n.args[1] : t;
      const std::optional<Rational> e =
          node(f).op == XOp::pow && node(f).args[0] == b ? rational(node(f).args[1]) : std::nullopt;
      if (!e || !e->is_integer() || *e < *k) {
        return std::nullopt;
      }
      scaled.emplace_back(times ? n.args[0] : number(Rational(1)), *e - *k);
    }
    std::vector<XId> parts;
    parts.reserve(scaled.size());
    for (const auto &[c, e] : scaled) {
      parts.push_back(mul(c, pow_open(b, number(e))));
    }
    return add(parts);
  };
  // whether every power a sum's body reads is past the enclosures' bits at this size (its index at its last value):
  // values the decider reads as open powers. A body that reads one within them (2^(n − 1), a number, beside an open
  // 2^(2n)) is the evaluator's, whose number is the same value at less work than forms mixing numbers and open powers.
  const auto opens = [&](PolyId body, std::optional<SymbolId> index, const Integer &last) {
    Assignment at = params;
    if (index) {
      at.set(*index, last);
    }
    // past (true), within (false), or no power with a positive exponent here (none)
    const auto past = [&](const Integer &base, PolyId exponent) -> std::optional<bool> {
      const std::expected<Rational, Error> e = ctx_.evaluate(exponent, at);
      if (!e || !e->is_integer() || e->sign() <= 0 || !(Integer(1) < math::abs(base))) {
        return std::nullopt;
      }
      return !fewest_power_bits(math::abs(base), e->numerator())
                  .as_natural_at_most(static_cast<std::uint64_t>(kEnclosureBits.back()));
    };
    bool open = false;
    std::vector<PolyId> pending{body};
    std::set<std::uint32_t> seen;
    while (!pending.empty()) {
      const PolyId q = pending.back();
      pending.pop_back();
      if (!seen.insert(q.value()).second) {
        continue;
      }
      for (const Term &term : ctx_.terms(q)) {
        for (const Factor &factor : ctx_.factors(term.monomial)) {
          const Symbol &s = ctx_.data(factor.symbol);
          std::optional<bool> read;
          if (s.kind == SymbolKind::power && s.name.empty()) {
            read = past(s.prime, s.args.front());
          } else if (s.kind == SymbolKind::opaque && s.op == OpaqueOp::pow) {
            if (const std::expected<Rational, Error> b = ctx_.evaluate(s.args[0], at); b && b->is_integer()) {
              read = past(b->numerator(), s.args[1]);
            }
          }
          if (read == false) {
            return false;
          }
          open = open || read == true;
          pending.insert(pending.end(), s.args.begin(), s.args.end());
        }
      }
    }
    return open;
  };
  using Walk = TraversalFrame<PolyId, std::expected<XId, Error>>;
  return Walk::run(p, [&](PolyId polynomial) -> Walk {
    const auto power = [&](XId base, XId exponent) {
      return powers == Powers::open ? pow_open(base, exponent) : pow(base, exponent);
    };
    std::vector<XId> terms;
    for (const Term &term : ctx_.terms(polynomial)) {
      std::vector<XId> factors{number(term.coefficient)};
      for (const Factor &factor : ctx_.factors(term.monomial)) {
        const Symbol &data = ctx_.data(factor.symbol);
        XId value;
        if (data.kind == SymbolKind::var) { // a free variable's value, a natural, where `params` gives one
          const Integer *given = params.find(factor.symbol);
          if (given == nullptr) {
            co_return fail(ErrorCode::misuse, "no value for " + ctx_.text(factor.symbol));
          }
          if (given->sign() < 0) {
            co_return fail(ErrorCode::domain, ctx_.text(factor.symbol) + " is a natural number, not " + given->text());
          }
          value = number(Rational(*given));
        } else if (data.kind == SymbolKind::param) {
          const Integer *given = params.find(factor.symbol);
          if (given == nullptr) {
            co_return fail(ErrorCode::misuse, "no value for " + data.name);
          }
          if (const Integer least = ctx_.domain().minimum(data.name); *given < least) {
            co_return fail(ErrorCode::domain,
                           data.name + " is at least " + least.text() + " on the domain, not " + given->text());
          }
          value = number(Rational(*given));
        } else if (data.kind == SymbolKind::power) {
          Integer base = data.prime;
          if (!data.name.empty()) {
            const std::optional<SymbolId> param =
                detail::find_symbol(ctx_, Symbol{.kind = SymbolKind::param, .name = data.name});
            const Integer *given = param.has_value() ? params.find(*param) : nullptr;
            if (given == nullptr) {
              co_return fail(ErrorCode::misuse, "no value for " + data.name);
            }
            if (const Integer least = ctx_.domain().minimum(data.name); *given < least) { // as a parameter factor's
              co_return fail(ErrorCode::domain,
                             data.name + " is at least " + least.text() + " on the domain, not " + given->text());
            }
            base = *given;
          }
          MARBLE_CO_TRY(exponent, co_await data.args.front());
          value = power(number(Rational(base)), exponent);
        } else if (data.kind == SymbolKind::opaque && data.op == OpaqueOp::pow) {
          // An index power whose exponent is no parameter's linear form (2^(2^N·i)): a natural power as pow makes it,
          // kept open past the bits budget, where the evaluator would refuse it even for a small circuit; a negative
          // one is left to the evaluator, which refuses it (a fraction is no index power's value).
          MARBLE_CO_TRY(base, co_await data.args[0]);
          MARBLE_CO_TRY(exponent, co_await data.args[1]);
          const std::optional<Rational> k = rational(exponent);
          if (!k || !k->is_integer() || k->sign() < 0) {
            co_return fail(ErrorCode::misuse, "a size reads " + ctx_.text(factor.symbol) +
                                                  (k ? " at a negative exponent" : " at an exponent past any number"));
          }
          value = power(base, exponent);
        } else if (data.kind == SymbolKind::opaque && (data.op == OpaqueOp::mod || data.op == OpaqueOp::div ||
                                                       data.op == OpaqueOp::shl || data.op == OpaqueOp::shr)) {
          // the integer operations as the denotation reads them (floor division and modulus, a / 0 = 0 and a mod 0 = a,
          // a shift by k a factor or a floor division of 2^|k|), by exact operations: −1 mod 2^n at n = 2^32, its power
          // open, is 2^n − 1 (ExactExprs::mod), where the evaluator would refuse a number past the bits budget
          MARBLE_CO_TRY(a, co_await data.args[0]);
          MARBLE_CO_TRY(b, co_await data.args[1]);
          const auto divided = [&](XId over) {
            if (is_zero(over) == Truth::yes) {
              return number(Rational(0));
            }
            const XId whole = sub(a, mod(a, over));
            return lowered(whole, over).value_or(quotient(whole, over));
          };
          if (data.op == OpaqueOp::mod) {
            value = mod(a, b);
          } else if (data.op == OpaqueOp::div) {
            value = divided(b);
          } else {
            const std::optional<Rational> k = rational(b);
            if (!k || !k->is_integer()) {
              co_return fail(ErrorCode::misuse, "a size shifts by " + text(b) + ", no integer");
            }
            const Integer left = data.op == OpaqueOp::shl ? k->numerator() : Integer(0) - k->numerator();
            const XId two = power(number(Rational(2)), number(Rational(math::abs(left))));
            value = left.sign() >= 0 ? mul(a, two) : divided(two);
          }
        } else if (data.kind == SymbolKind::opaque && data.op == OpaqueOp::isum && data.args.size() == 2 &&
                   ctx_.constant_value(data.args[0]) && !binds(data.args[1])) {
          // Σ_{i < E} f(i) over a range of the program's, its body binding no sum of its own: f at each i, as exact
          // operations, so that the squares of six components of n bits each stay sums of open powers where the
          // evaluator would build 2^(2n)'s digits; E bodies, as the evaluator's E points
          const Rational extent = *ctx_.constant_value(data.args[0]);
          const PolyId body = data.args[1]; // copies: substituting interns symbols
          const std::optional<SymbolId> index = detail::find_symbol(ctx_, Symbol{.kind = SymbolKind::var, .name = "1"});
          // E bodies, a step each at least: past what the meter affords, the evaluator's refusal names the amount (a
          // sum over 2^100 values)
          const std::optional<std::uint64_t> count =
              extent.numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
          if (!count || !ctx_.affords_ops(SaturatingCount(*count) * kStepOps) ||
              !opens(body, index, extent.numerator() - Integer(1))) {
            co_return fail(ErrorCode::misuse,
                           "a size reads " + ctx_.text(factor.symbol) + ", a number the evaluator gives");
          }
          std::vector<XId> parts;
          for (Integer i(0); Rational(i) < extent; i += Integer(1)) {
            PolyId at = body;
            if (index) {
              const std::array<std::pair<SymbolId, PolyId>, 1> map{{{*index, ctx_.constant(Rational(i), Sort::index)}}};
              MARBLE_CO_TRY(substituted, ctx_.substitute(body, map));
              at = substituted;
            }
            MARBLE_CO_TRY(part, co_await at);
            parts.push_back(part);
          }
          value = add(parts);
        } else {
          co_return fail(ErrorCode::misuse,
                         "a size reads " + ctx_.text(factor.symbol) + ", which has no symbolic value");
        }
        factors.push_back(factor.exponent == 1 ? value : power(value, number(Rational(factor.exponent))));
      }
      terms.push_back(mul(factors));
    }
    co_return add(terms);
  });
}

std::optional<BudgetRemedy> ExactExprs::open_power_limit(XId c, Powers powers) const {
  std::vector<XId> pending{c};
  std::set<std::uint32_t> seen;
  while (!pending.empty()) {
    const XId e = pending.back();
    pending.pop_back();
    if (!seen.insert(e.value).second) {
      continue;
    }
    const Node &n = node(e);
    if (n.op == XOp::pow) {
      const auto base = rational(n.args[0]);
      const auto exponent = rational(n.args[1]);
      if (base && exponent) {
        if (!exponent->is_integer())
          return BudgetRemedy::fixed("exact rational power");
        const auto &largest =
            base->numerator().bits() >= base->denominator().bits() ? base->numerator() : base->denominator();
        const Integer least = fewest_power_bits(largest, math::abs(exponent->numerator()));
        const auto cap = static_cast<std::uint64_t>(kEnclosureBits.back());
        if (powers == Powers::open && !least.as_natural_at_most(cap))
          return BudgetRemedy{
              .kind = BudgetRemedy::Kind::fixed, .limit = "open power precision", .need = least.text(), .maximum = cap};
        if (powers == Powers::open && ctx_.budget().number_bits >= cap)
          return BudgetRemedy::fixed("open power precision");
        return BudgetRemedy::forSetting(knobName(Knob::number_bits), ctx_.budget().number_bits,
                                        least.as_natural_at_most(ctx_.budget().number_bits) ? "" : least.text());
      }
    }
    pending.insert(pending.end(), n.args.begin(), n.args.end());
  }
  return std::nullopt;
}

} // namespace marble::math
