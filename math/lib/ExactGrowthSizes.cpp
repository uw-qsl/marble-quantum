// The growth classes' size polynomials (ExactExpr.h; ExactGrowth.cpp walks the expressions): which grow in a
// parameter, which are proved superpolylog, the bounds of one (size_bound: its class and whether its bits are polylog),
// and log_of, the bits of an expression.

#include <algorithm>
#include <optional>
#include <set>
#include <span>
#include <variant>

#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

#include "Store.h"

namespace marble::math {
namespace {

// p (or −p) a polynomial in one size parameter N whose term of the highest degree d ≥ 1 is positive: it grows as N^d,
// its other terms o(N^d) whatever their signs (N² − 2·N + 2, a diagonal's last entry); false for any other p.
bool leadingTermGrows(const Context &ctx, PolyId p, bool negated, const std::set<std::string, std::less<>> &sizes) {
  std::optional<SymbolId> n;
  std::uint32_t degree = 0;
  int sign = 0;
  for (const Term &term : ctx.terms(p)) {
    const auto factors = ctx.factors(term.monomial);
    if (factors.empty()) {
      continue; // a constant
    }
    const Symbol &s = ctx.data(factors.front().symbol);
    if (factors.size() != 1 || s.kind != SymbolKind::param || !sizes.contains(s.name) ||
        (n && *n != factors.front().symbol)) {
      return false;
    }
    n = factors.front().symbol;
    if (factors.front().exponent > degree) {
      degree = factors.front().exponent;
      sign = negated ? -term.coefficient.sign() : term.coefficient.sign();
    }
  }
  return n.has_value() && sign > 0;
}

} // namespace

bool ExactExprs::grows_in_a_parameter(PolyId e) const {
  using Walk = TraversalFrame<PolyId, bool>;
  return Walk::run(e, [this](PolyId value) -> Walk {
    // proved: every term but the constant a positive coefficient times growing factors, parameters and powers whose
    // exponents grow (a prime's, or a parameter's of a base at least 2), one term at least. A negative term is never
    // proved: n - 5 div(n, 5) is n mod 5, at most 4, and 2.0^(n mod 5) is bounded.
    bool grows = false;
    for (const Term &t : ctx_.terms(value)) {
      if (ctx_.factors(t.monomial).empty()) {
        continue; // a constant taken off: n - 5 grows
      }
      if (t.coefficient.sign() < 0) {
        co_return false;
      }
      for (const Factor &factor : ctx_.factors(t.monomial)) {
        const Symbol &s = ctx_.data(factor.symbol);
        if (s.kind != SymbolKind::param &&
            !(s.kind == SymbolKind::power && s.args.size() == 1 &&
              (s.name.empty() || ctx_.domain().minimum(s.name) >= Integer(2)) && (co_await s.args[0]))) {
          co_return false;
        }
      }
      grows = true;
    }
    co_return grows;
  });
}

bool ExactExprs::superpolylog_size(PolyId p, bool negated) const {
  if (leadingTermGrows(ctx_, p, negated, size_params_)) {
    return true;
  }
  bool found = false;
  Assignment at; // nondecreasing's scratch
  for (const Term &term : ctx_.terms(p)) {
    if ((negated ? -term.coefficient.sign() : term.coefficient.sign()) <= 0 && !ctx_.factors(term.monomial).empty()) {
      return false; // a difference of growing terms: not proved (a constant taken off is: 2·N − 2)
    }
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      // Every factor nondecreasing by its form, a parameter or a prime's power of a nondecreasing exponent: a factor
      // that can shrink makes the term small (p·(1 div p) is at most 1, and p·2^(−p) goes to 0).
      const Symbol &s = ctx_.data(factor.symbol);
      const bool power = s.kind == SymbolKind::power && s.name.empty() && s.args.size() == 1;
      if (s.kind != SymbolKind::param && !(power && monotone(s.args[0], 1, at))) {
        return false;
      }
      found = found || (s.kind == SymbolKind::param && size_params_.contains(s.name)) || // polynomial in N
              (power && grows_in_a_parameter(s.args[0]));
    }
  }
  return found;
}

bool ExactExprs::below_zero(XId e) const {
  // through a product too, as growth_of_widths reads k·X (2·(w(n) − 5) is below 0 at n = 1),
  // a negative number factor below 0 itself
  return form_predicate(FormPredicate::below_zero, e);
}

bool ExactExprs::log_of(XId e, const std::set<std::string, std::less<>> &logParams, GrowthMemo &memo) const {
  using Frame = TraversalFrame<XId, bool>;
  return Frame::run(e, [&](XId value) -> Frame {
    if (const auto found = memo.logOf.find(value.value); found != memo.logOf.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[value.value];
    const auto keep = [&](bool result) {
      memo.logOf.emplace(value.value, result);
      return result;
    };
    if (memo.of.at(value.value) <= Growth::polylog) {
      co_return keep(true);
    }
    if (n.op == XOp::size) { // a variable free in it has no range here
      const Context::Store::PolyEntry &entry = ctx_.store().polys[n.leaf];
      co_return keep(!entry.reads_a_variable() && size_bound(PolyId(n.leaf), logParams, memo).bits);
    }
    if (n.op == XOp::mod && at_least_one(n.args[1])) { // |a mod m| < m for m at least 1 (growth_at's mod)
      co_return keep((co_await n.args[1]));
    }
    if (n.op == XOp::pow) { // log|b^x| = x·log|b|; below 0, |b|^x is bounded where b is bounded below or fixed
      co_return keep(memo.of.at(n.args[1].value) <= Growth::polylog && (co_await n.args[0]) &&
                     (positive_form(n.args[1]) || bounded_away(n.args[0]) || parameter_free(n.args[0])));
    }
    if (n.op == XOp::quotient) { // |a / b| ≤ |a| / c for |b| at least a positive c (a / 0 = 0)
      co_return keep((co_await n.args[0]) && (at_least_one(n.args[1]) || bounded_away(n.args[1])));
    }
    // log|Σ| ≤ log k + the parts' largest, log|Π| their sum; |a mod m| ≤ max(|a|, |m|); log √a = (log a)/2
    if (n.op != XOp::add && n.op != XOp::mul && n.op != XOp::max && n.op != XOp::abs && n.op != XOp::sqrt &&
        n.op != XOp::mod) {
      co_return keep(false);
    }
    for (const XId child : n.args) {
      if (!(co_await child)) {
        co_return keep(false);
      }
    }
    co_return keep(true);
  });
}

ExactExprs::SizeBound ExactExprs::size_bound(PolyId p, const std::set<std::string, std::less<>> &logParams,
                                             GrowthMemo &memo) const {
  using Operands = std::span<const PolyId>;
  using Request = std::variant<PolyId, const Symbol *, Operands>;
  using Walk = TraversalFrame<Request, SizeBound>;
  const auto combined = [](Operands parts) -> Walk {
    SizeBound out;
    for (const PolyId part : parts) {
      const SizeBound a = (co_await Request(part));
      out = {.magnitude = std::max(out.magnitude, a.magnitude), .bits = out.bits && a.bits};
    }
    co_return out;
  };
  const auto operation = [&](const Symbol &s) -> Walk {
    const SizeBound none{.magnitude = Growth::uncertified, .bits = false};
    const SizeBound bounded{.magnitude = Growth::constant, .bits = true};
    switch (s.op) {
    case OpaqueOp::div: // |a div m| ≤ |a| (a div 0 = 0)
      co_return (co_await Request(s.args[0]));
    case OpaqueOp::mod:  // |a mod m| ≤ max(|a|, |m|) (a mod 0 = a)
    case OpaqueOp::and_: // a & b and a xor b in [−2^K, 2^K) where a and b are (two's complement)
    case OpaqueOp::xor_:
    case OpaqueOp::floor: // |⌊Re s⌋| ≤ |s| + 1
    case OpaqueOp::sqrt:  // |√s| = √|s|
    case OpaqueOp::conj:  // |conj s| = |s|
    case OpaqueOp::isum:  // |Σ_x f| ≤ the box's count times the largest |f|: its extents', then f's (no class, reading
                          // x)
      co_return (co_await Request(Operands(s.args)));
    case OpaqueOp::shl: // |a << k| and |a >> k| at most |a|·2^|k|
    case OpaqueOp::shr:
    case OpaqueOp::pow: { // |a^e| ≤ max(1, |a|)^|e| (an index a^e with e < 0 is 0, ±1 at a = ±1)
      const SizeBound a = (co_await Request(s.args[0]));
      const Growth e = (co_await Request(s.args[1])).magnitude;
      co_return {.magnitude = e == Growth::constant ? a.magnitude : Growth::uncertified,
                 .bits = a.bits && e <= Growth::polylog};
    }
    case OpaqueOp::exp: { // |e^s| ≤ e^|s|
      const Growth e = (co_await Request(s.args[0])).magnitude;
      co_return {.magnitude = e == Growth::constant ? Growth::constant : Growth::uncertified,
                 .bits = e <= Growth::polylog};
    }
    case OpaqueOp::iprod: { // |Π_x f| ≤ max(1, the largest |f|)^(the box's count)
      const SizeBound count = (co_await Request(Operands(s.args).first(s.args.size() - 1)));
      const SizeBound f = (co_await Request(s.args.back()));
      co_return {.magnitude = count.magnitude == Growth::constant ? f.magnitude : Growth::uncertified,
                 .bits = count.magnitude <= Growth::polylog && f.bits};
    }
    case OpaqueOp::parity: // 0 or 1
    case OpaqueOp::eq:
    case OpaqueOp::lt:
    case OpaqueOp::value: // a const: one number at every size
    case OpaqueOp::im:
    case OpaqueOp::pi:
      co_return bounded;
    case OpaqueOp::lookup: { // an entry or 0: of a constant shape, as many entries at every size, each may read
                             // parameters; a shape in the parameters (dynamic multiplicity) gives no bound
      const Table *table = find_table(ctx_, s.name);
      const bool fixed =
          table != nullptr && std::ranges::all_of(table->shape, [&](PolyId e) { return ctx_.is_constant(e); });
      co_return fixed ? (co_await Request(Operands(table->entries))) : none;
    }
    case OpaqueOp::slookup: // a scalar table's entries are not in the Context: a table of fixed entries is bounded
      co_return fixed_tables_.contains(s.name) ? bounded : none;
    case OpaqueOp::log: // |log s|, |1/s| and |s^e| grow as s goes to 0, which a size's form does not bound
    case OpaqueOp::inv:
    case OpaqueOp::spow:
      co_return none;
    }
    co_return none; // a value that is not an enumerator
  };
  const auto polynomial = [&](PolyId value) -> Walk {
    if (const auto found = memo.sizes.find(value.value()); found != memo.sizes.end()) {
      co_return found->second;
    }
    SizeBound out;
    for (const Term &term : ctx_.terms(value)) {
      for (const Factor &factor : ctx_.factors(term.monomial)) {
        const Symbol &s = ctx_.data(factor.symbol);
        SizeBound f{.magnitude = Growth::uncertified, .bits = false}; // for a kind that is not an enumerator
        switch (s.kind) {
        case SymbolKind::param:
          f = {.magnitude = logParams.contains(s.name) ? Growth::polylog : Growth::uncertified, .bits = true};
          break;
        case SymbolKind::var:
          f = {.magnitude = Growth::uncertified, .bits = true};
          break;
        case SymbolKind::power:
          f = {.magnitude = ctx_.is_constant(s.args[0]) ? Growth::constant : Growth::uncertified,
               .bits = (co_await Request(s.args[0])).magnitude <= Growth::polylog};
          break;
        case SymbolKind::opaque:
          f = co_await Request(&s);
          break;
        }
        // a class above polylog bounds no product (N div N is 1): superpolylog is proved of whole sizes only
        out = {.magnitude = std::max(out.magnitude, f.magnitude <= Growth::polylog ? f.magnitude : Growth::uncertified),
               .bits = out.bits && f.bits};
      }
    }
    if (superpolylog_size(value)) {
      out.magnitude = Growth::superpolylog;
    }
    memo.sizes.emplace(value.value(), out);
    co_return out;
  };
  return Walk::run(Request(p), [&](Request request) {
    if (const auto *value = std::get_if<PolyId>(&request)) {
      return polynomial(*value);
    }
    if (const auto *symbol = std::get_if<const Symbol *>(&request)) {
      return operation(**symbol);
    }
    return combined(std::get<Operands>(request));
  });
}

bool ExactExprs::grows_linearly(XId e) const { return form_predicate(FormPredicate::grows_linearly, e); }

} // namespace marble::math
