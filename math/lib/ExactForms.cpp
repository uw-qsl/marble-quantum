// The normal forms of the exact expressions' unary operations and quotients (ExactExpr.h): each folds where its value
// is a rational, a root of unity, or a square root of a rational, and arccos takes its reflected form.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "ExactDecider.h"
#include "ExactNumbers.h"
#include "Metered.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/ExponentOfTwo.h"

namespace marble::math {
namespace {

Rational frac(std::int64_t p, std::int64_t q) { return *Rational::fraction(Integer(p), Integer(q)); }

// The integer, when c is a number that is one.
std::optional<Integer> integer_of(const std::optional<Rational> &q) {
  return q.has_value() && q->is_integer() ? std::optional(q->numerator()) : std::nullopt;
}

// base^exponent as the Context's polynomial where the Context holds that power as a size: an integer base b ≥ 2 to an
// index exponent decided ≥ 0 is the Context's index power (its one rule, a monomial of powers: 12^n is 2^(2n)·3^n), so
// that one value has one form, the same size the extents and the programs' index powers are. This bridges the two
// arenas' powers. nullopt elsewhere: a base below 1 or a fraction, whose Laurent power (2^(−n), 3^n·2^(−n)) the growth
// of a size does not read as the pow node's (a power symbol of a non-constant exponent is uncertified, (1/2)^n is a
// constant, (3/2)^n superpolylog); an exponent not decided ≥ 0 (the language's index power is 0 below it); or past
// the recipe's limits, in a scope of its own. There the pow node is the same value.
std::optional<PolyId> sizePower(const ExactExprs &x, XId base, XId exponent) {
  const std::optional<Rational> b = x.rational(base);
  if (!b.has_value() || !b->is_integer() || b->sign() <= 0 || x.node(exponent).op != XOp::size) {
    return std::nullopt;
  }
  Context &ctx = x.context();
  const PolyId e(x.node(exponent).leaf);
  if (ctx.sort(e) != Sort::index) {
    return std::nullopt;
  }
  const MeterScope scope(ctx, ScopeKind::decision, ctx.budget().decision_steps);
  const std::array parts = {ctx.constant(*b, Sort::index), e};
  const std::expected<PolyId, Error> p = ctx.opaque(OpaqueOp::pow, parts);
  // a monomial of powers; an atom pow(b, e) is the language's index power, 0 where e < 0, not this value
  const auto terms = p && !scope.refusal() ? ctx.terms(*p) : std::span<const Term>();
  const bool powers =
      terms.size() == 1 && std::ranges::all_of(ctx.factors(terms.front().monomial), [&](const Factor &f) {
        return ctx.data(f.symbol).kind == SymbolKind::power;
      });
  return powers ? std::optional(*p) : std::nullopt;
}

} // namespace

// a and b with the factors the two share, decided nonzero, taken out, each the product of the rest: (f·p) / (f·q) is
// p / q for f ≠ 0, also at q = 0 (both sides 0). A number is not cancelled (a product folds its numbers). none where
// they share no such factor. The product of the rest may distribute its number over a sum and so make a factor the
// other side has: 2π(1 + π) over π·e·(2 + 2π) leaves 2 + 2π over e·(2 + 2π), which quotient's next round cancels.
std::optional<std::pair<XId, XId>> ExactExprs::cancel_common(XId a, XId b) {
  const auto factors = [&](XId c) {
    return nodes_[c.value].op == XOp::mul ? nodes_[c.value].args : std::vector<XId>{c};
  };
  std::vector<XId> top = factors(a);
  std::vector<XId> bottom = factors(b);
  bool any = false;
  for (std::size_t i = 0; i < bottom.size(); ++i) {
    if (nodes_[bottom[i].value].op == XOp::number) {
      continue;
    }
    const auto at = std::ranges::find(top, bottom[i]);
    if (at == top.end() || is_zero_on_domain(bottom[i]) != Truth::no) {
      continue;
    }
    top.erase(at);
    bottom.erase(bottom.begin() + static_cast<std::ptrdiff_t>(i--));
    any = true;
  }
  if (!any) {
    return std::nullopt;
  }
  const XId above = mul(top);
  const XId below = mul(bottom);
  return std::pair(above, below);
}

// c where a = c·b for a rational c ≠ 0 by their forms: the first term of b that is no number, its coefficient in each,
// and c·b built and compared (a sum's c·(x + y) distributes, so its form is a's where the values are); nullopt else.
std::optional<Rational> ExactExprs::ratio(XId a, XId b) {
  const auto coefficient = [&](XId term) -> std::pair<Rational, XId> { // term = k·t, t no number
    const Node &n = nodes_[term.value];
    if (n.op == XOp::mul && n.args.size() == 2 && nodes_[n.args[0].value].op == XOp::number) {
      return {nodes_[n.args[0].value].number, n.args[1]};
    }
    return {Rational(1), term};
  };
  const auto terms = [&](XId s) {
    const Node &n = nodes_[s.value];
    return n.op == XOp::add ? n.args : std::vector<XId>{s};
  };
  const std::vector<XId> bs = terms(b);
  const auto lead = std::ranges::find_if(bs, [&](XId t) { return nodes_[t.value].op != XOp::number; });
  if (lead == bs.end() || nodes_[a.value].op != nodes_[b.value].op) {
    return std::nullopt;
  }
  const auto [kb, t] = coefficient(*lead);
  for (const XId term : terms(a)) {
    if (const auto [ka, u] = coefficient(term); u == t && !ka.is_zero()) {
      const Rational c = ka * *Rational::fraction(kb.denominator(), kb.numerator());
      return mul(number(c), b) == a ? std::optional(c) : std::nullopt;
    }
  }
  return std::nullopt;
}

// A round for each cancellation of shared factors, the next reading the quotient of what is left, until the operands
// share none (cancel_common).
XId ExactExprs::quotient(XId a, XId b) {
  while (true) {
    if (a == XId{} || b == XId{}) {
      return XId{};
    }
    if (rational(a) == Rational(0)) {
      return a; // 0 / b = 0, including 0 / 0
    }
    const std::optional<Rational> y = rational(b);
    if (y.has_value() && y->is_zero()) {
      return number(Rational(0)); // a / 0 = 0
    }
    // A long number over or under open powers of numbers that may be no longer: those written out (written_beside),
    // so that a value kept open over the same value written out is 1.
    if (const std::optional<Rational> x = rational(a); x.has_value() != y.has_value()) {
      const Rational &written = x.has_value() ? *x : *y;
      const std::uint64_t beside = std::max(written.numerator_bits(), written.denominator_bits());
      XId &open = x.has_value() ? b : a;
      if (beside > open_power_bits()) {
        if (const std::optional<Rational> value = written_beside(open, beside)) {
          open = number(*value);
          continue;
        }
      }
    }
    if (y.has_value()) {
      return mul(number(*Rational::fraction(y->denominator(), y->numerator())), a);
    }
    if (a == b && is_zero_on_domain(a) == Truth::no) { // a / a = 1, a decided nonzero
      return number(Rational(1));
    }
    if (const std::optional<Rational> c = ratio(a, b); c.has_value() && is_zero_on_domain(b) == Truth::no) {
      return number(*c); // (c·b) / b = c: (−2 + log 3) / (2 − log 3) is −1 by its form, an arccos's argument
    }
    if (const std::optional<std::pair<XId, XId>> cancelled = cancel_common(a, b)) {
      std::tie(a, b) = *cancelled;
      continue;
    }
    if (const std::optional<std::pair<Rational, int>> sq = rational_square(b)) { // b = ±√t, t > 0: a·b / t
      return mul(std::vector<XId>{a, b, number(*Rational::fraction(sq->first.denominator(), sq->first.numerator()))});
    }
    if (nodes_[b.value].op == XOp::root) {
      return mul(a, root(-nodes_[b.value].number));
    }
    return make(Node{.op = XOp::quotient, .args = {a, b}});
  }
}

XId ExactExprs::abs(XId a) { return Traversal<XId>::run(visit(&ExactExprs::abs_step, this, a)); }

Traversal<XId> ExactExprs::abs_step(XId a) {
  const Node &n = nodes_[a.value];
  if (n.op == XOp::number) {
    co_return number(n.number.sign() < 0 ? -n.number : n.number);
  }
  if (n.op == XOp::root) {
    co_return number(Rational(1));
  }
  if (decider().nonnegative_by_form(a) == Truth::yes) { // π, √d, e^x for x real, |x|, and their products
    co_return a;
  }
  // A closed real value whose sign is decided: itself or its negation (√2 − 1, so that (√2 − 1)/|√2 − 1| is 1 by its
  // form and an arccos of it is decided).
  if (closed(a) && decider().real_by_form(a) == Truth::yes) {
    const XId zero = number(Rational(0));
    if (less(a, zero) == Truth::no) {
      co_return a;
    }
    if (less(zero, a) == Truth::no && is_zero(a) == Truth::no) {
      co_return neg(a);
    }
  }
  // An open real value of one sign on the domain by its range (range_by_form): itself or its negation, so that a value
  // has one form whichever sign it is written with. The negation takes the form a positive value has, which growth
  // reads as it reads |a|: a size's polynomial negated (N² + 1, not −1·(−N² − 1)), a sum's terms (through add, which
  // distributes a number over a sum).
  if (!closed(a)) {
    const Range r = range_by_form(a);
    if (r.lo && r.lo->sign() >= 0) {
      co_return a;
    }
    if (r.hi && r.hi->sign() <= 0) {
      if (n.op == XOp::size) {
        const MeterScope scope(ctx_, ScopeKind::decision, ctx_.budget().decision_steps);
        if (const std::expected<PolyId, Error> p = ctx_.neg(PolyId(n.leaf)); p && !scope.refusal()) {
          co_return size(*p);
        }
      }
      co_return add(std::span<const XId>({neg(a)}));
    }
  }
  if (n.op == XOp::mul) { // |x·y| = |x|·|y|
    std::vector<XId> parts;
    parts.reserve(n.args.size());
    for (const XId f : n.args) {
      parts.push_back(co_await visit(&ExactExprs::abs_step, this, f));
    }
    co_return mul(parts);
  }
  // |√z| = √|z| (the principal root's modulus), |x / y| = |x| / |y| (1/0 = 0 both), |e^z| = e^(Re z): so that the
  // modulus of a root of unity's root is 1 by its form, and an angle such as arccos(|√(e^(2πi/3))|) is decided.
  if (n.op == XOp::sqrt) {
    const XId z = n.args[0]; // a copy: building makes nodes
    const XId modulus = co_await visit(&ExactExprs::abs_step, this, z);
    co_return co_await visit(&ExactExprs::sqrt_step, this, modulus);
  }
  if (n.op == XOp::quotient) {
    const XId x = n.args[0];
    const XId y = n.args[1];
    const XId top = co_await visit(&ExactExprs::abs_step, this, x);
    const XId bottom = co_await visit(&ExactExprs::abs_step, this, y);
    co_return quotient(top, bottom);
  }
  if (n.op == XOp::exp) {
    if (const std::optional<std::pair<XId, XId>> z = parts(n.args[0]); z.has_value()) {
      co_return exp(z->first);
    }
  }
  // |x + iy| = √(x² + y²) of a closed complex sum by its parts, so that moduli equal in value are equal in form where
  // the parts reduce (|1 + e^(2πi/3)| is √(1/4 + 3/4) = 1); a real one keeps its node, whose enclosure near 0 is
  // [0, ε] where √(x²)'s is not; a shared sum too (its terms are not read: shared_sum)
  if (n.op == XOp::add && closed(a) && !shared_sum(a) && decider().real_by_form(a) != Truth::yes) {
    if (const std::optional<std::pair<XId, XId>> z = parts(a); z.has_value()) {
      const auto [x, y] = *z;         // a copy: building makes nodes
      if (is_zero(y) == Truth::yes) { // real by its parts (ω + ω̄): its real part's modulus
        if (x == a) {
          co_return make(Node{.op = XOp::abs, .args = {a}});
        }
        co_return co_await visit(&ExactExprs::abs_step, this, x);
      }
      co_return co_await visit(&ExactExprs::sqrt_step, this, add(mul(x, x), mul(y, y)));
    }
  }
  // |x^k| = |x|^k for a real k, an integer's too, so (−3/2)^N's α is (3/2)^N, whose growth is read. For a complex k it
  // is |x|^Re k · e^(−Im k · arg x) ((−1)^(i√2) is e^(−π√2), not of modulus 1), kept as the abs node.
  if (n.op == XOp::pow && (rational(n.args[1]).has_value() || decider().real_by_form(n.args[1]) == Truth::yes)) {
    const XId exponent = n.args[1]; // a copy: building makes nodes
    const XId base = co_await visit(&ExactExprs::abs_step, this, n.args[0]);
    co_return co_await visit(&ExactExprs::power_step, this, base, exponent, ctx_.budget().number_bits);
  }
  // Of a real b ≠ 0 of decided sign, θ = arg b (0 or π), by the exponent's parts: |b|^Re z · e^(−Im z · θ), so that
  // |2^(i·k)| is 1 by its form.
  if (n.op == XOp::pow && decider().real_by_form(n.args[0]) == Truth::yes) {
    const XId b = n.args[0];
    const XId z = n.args[1];
    const XId zero = number(Rational(0));
    const Truth negative = less(b, zero);
    if (negative == Truth::yes || less(zero, b) == Truth::yes) {
      if (const std::optional<std::pair<XId, XId>> parts_of = parts(z); parts_of.has_value()) {
        const auto [re, im] = *parts_of;
        const XId theta = negative == Truth::yes ? pi() : zero;
        const XId modulus = co_await visit(&ExactExprs::abs_step, this, b);
        const XId raised = co_await visit(&ExactExprs::power_step, this, modulus, re, ctx_.budget().number_bits);
        co_return mul(raised, exp(neg(mul(im, theta))));
      }
    }
  }
  co_return make(Node{.op = XOp::abs, .args = {a}});
}

XId ExactExprs::sqrt(XId a) { return Traversal<XId>::run(visit(&ExactExprs::sqrt_step, this, a)); }

Traversal<XId> ExactExprs::sqrt_step(XId a) {
  if (const std::optional<Rational> x = rational(a)) {
    if (x->sign() < 0) { // the principal root: √−q = i·√q
      const XId i = imag();
      co_return mul(i, co_await visit(&ExactExprs::sqrt_step, this, number(-*x)));
    }
    // √(p/q) = √(p·q) / q, then the square part of p·q out of the root (one form, whatever its size: no text a reader
    // evaluates is written from it)
    charge(detail::product_ops(detail::limbs(x->numerator().bits()), detail::limbs(x->denominator().bits())));
    const Split parts = split(x->numerator() * x->denominator());
    const XId c = number(*Rational::fraction(parts.square, x->denominator()));
    if (parts.free == Integer(1)) {
      co_return c;
    }
    co_return mul(c, make(Node{.op = XOp::sqrt, .args = {number(Rational(parts.free))}}));
  }
  // Read a closed even power b^(2m) by the sign of its base: |b|^m, b^m for b ≥ 0 and (−b)^m for b < 0 (a base twice
  // in a product is its square: ExactPowers.cpp), kept open as the radicand was: √(3^2000) is 3^1000, never its digits.
  // A number's higher power whose half would be a number stays under the root (√((1/2)^1024) is ε^(1/2) to the decider
  // of small powers, ExactSmall.cpp; the number 2^−512 would not be); its square is its modulus (√(8²) is 8, 8² past a
  // bits budget of 6). During substitution the same operation applies after the target values are available.
  const Node &radicand = node(a);
  const std::optional<Rational> exponent = radicand.op == XOp::pow ? rational(radicand.args[1]) : std::nullopt;
  if (exponent && exponent->is_integer() && exponent->sign() > 0 && math::trailing_zeros(exponent->numerator()) > 0 &&
      closed(radicand.args.front())) {
    const XId base = radicand.args.front(); // copies: building makes nodes
    const XId half = number(*exponent * *Rational::fraction(Integer(1), Integer(2)));
    // b^m, |b|^m where b ≥ 0
    const XId raised = co_await visit(&ExactExprs::power_step, this, base, half, open_power_bits());
    if (*exponent == Rational(2) || !rational(base) || !rational(raised)) {
      if (decider().nonnegative_by_form(base) == Truth::yes) {
        co_return raised;
      }
      // A first enclosure can settle the sign without expanding the power or its exact coefficients.
      const auto &ball = decider().enclose(base, kEnclosureBits.front());
      if (arb_is_zero(acb_imagref(ball.get())) != 0) {
        if (arb_is_nonnegative(acb_realref(ball.get())) != 0) {
          co_return raised;
        }
        if (arb_is_negative(acb_realref(ball.get())) != 0) {
          co_return co_await visit(&ExactExprs::power_step, this, neg(base), half, open_power_bits());
        }
      }
    }
  }
  if (nodes_[a.value].op == XOp::mul && nodes_[nodes_[a.value].args[0].value].op == XOp::number &&
      nodes_[nodes_[a.value].args[0].value].number.sign() > 0 &&
      nodes_[nodes_[a.value].args[0].value].number != Rational(1)) {
    // √(c·z) = √c·√z for a rational c > 0 and any z (the argument's angle is z's): the number out of the root, so that
    // √(2·P) and √P share the factor √P (a quotient of them is a number)
    const std::vector<XId> factors = nodes_[a.value].args; // a copy: building makes nodes
    const std::vector<XId> rest(factors.begin() + 1, factors.end());
    const XId number_root = co_await visit(&ExactExprs::sqrt_step, this, factors[0]);
    co_return mul(number_root, co_await visit(&ExactExprs::sqrt_step, this, mul(rest)));
  }
  if (nodes_[a.value].op == XOp::add) {
    // a sum's content c = p/q (the gcd of its terms' coefficients over the lcm of their denominators, positive) with
    // p·q = s²·f: √a = (s/q)·√(f·a/c), its radicand's content square-free, so that one value has one form here:
    // √(60 + 4·√221) is 2·√(15 + √221), an equality balls cannot decide, since their difference's ball always holds 0.
    const std::vector<XId> terms = nodes_[a.value].args; // a copy: building makes nodes
    const auto coefficient = [&](XId t) {
      const Node &n = nodes_[t.value];
      if (n.op == XOp::number) {
        return n.number;
      }
      return n.op == XOp::mul && nodes_[n.args[0].value].op == XOp::number ? nodes_[n.args[0].value].number
                                                                           : Rational(1);
    };
    Integer top(0);
    Integer bottom(1);
    for (const XId t : terms) {
      const Rational k = coefficient(t);
      top = math::gcd(top, math::abs(k.numerator()));
      bottom = math::lcm(bottom, k.denominator());
    }
    // Always, so that equal roots have one form: √(1 + 2⁻⁶⁰√2) and its equal 2⁻³⁰·√(2⁶⁰ + √2) normalize alike.
    if (!top.is_zero()) {
      const Split parts = split(top * bottom);
      if (parts.square != Integer(1) || bottom != Integer(1)) {
        const Rational scale = *Rational::fraction(parts.free * bottom, top); // f / c
        std::vector<XId> scaled;
        scaled.reserve(terms.size());
        for (const XId t : terms) {
          scaled.push_back(mul(number(scale), t));
        }
        co_return mul(number(*Rational::fraction(parts.square, bottom)),
                      make(Node{.op = XOp::sqrt, .args = {add(scaled)}}));
      }
    }
  }
  co_return make(Node{.op = XOp::sqrt, .args = {a}});
}

XId ExactExprs::pow(XId base, XId exponent) { return power(base, exponent, ctx_.budget().number_bits); }

std::uint64_t ExactExprs::open_power_bits() const {
  return std::min<std::uint64_t>(ctx_.budget().number_bits, kEnclosureBits.back());
}

XId ExactExprs::pow_open(XId base, XId exponent) { return power(base, exponent, open_power_bits()); }

XId ExactExprs::power(XId base, XId exponent, std::uint64_t bits) {
  return Traversal<XId>::run(visit(&ExactExprs::power_step, this, base, exponent, bits));
}

Traversal<XId> ExactExprs::power_step(XId base, XId exponent, std::uint64_t bits) {
  if (base == XId{} || exponent == XId{}) {
    co_return XId{};
  }
  const std::optional<Integer> k = integer_of(rational(exponent));
  if (k.has_value() && k->is_zero()) {
    co_return number(Rational(1)); // s^0 = 1, 0^0 included
  }
  if (k.has_value() && *k == Integer(1)) {
    co_return base;
  }
  // (b^t)^k = b^(t·k) for an integer k: exp(t·Log b)^k = exp(k·t·Log b), and 0^s = 0 for s ≠ 0 both ways, so that
  // ((−2)^(1/3))^3 is −2 by its form
  if (k.has_value() && nodes_[base.value].op == XOp::pow) {
    const XId b = nodes_[base.value].args[0]; // copies: building makes nodes
    const XId t = nodes_[base.value].args[1];
    co_return co_await visit(&ExactExprs::power_step, this, b, mul(t, number(Rational(*k))), bits);
  }
  // a number exponent, the principal power: 0^t = 0 for t ≠ 0, and b^(p/2) = (√b)^p for a fraction p/2, so x^0.5
  // is √x
  if (!k.has_value() && rational(base) == Rational(0) && closed(exponent)) {
    const Truth zero = is_zero(exponent); // 0^0 = 1 where t is 0 by a decision, not its form (log 4 − 2 log 2)
    if (zero != Truth::unknown) {
      co_return number(Rational(zero == Truth::yes ? 1 : 0));
    }
  }
  if (rational(base) == Rational(1)) {
    co_return base; // 1^t = exp(t log 1) = 1
  }
  if (const std::optional<PolyId> p = sizePower(*this, base, exponent)) {
    co_return size(*p);
  }
  if (const std::optional<Rational> t = rational(exponent); t.has_value() && !k.has_value()) {
    if (t->denominator() == Integer(2)) {
      const XId root = co_await visit(&ExactExprs::sqrt_step, this, base);
      co_return co_await visit(&ExactExprs::power_step, this, root, number(Rational(t->numerator())), bits);
    }
    // a positive rational base that is a q-th power: its root's power, exactly (8^(1/3) is 2)
    if (const std::optional<Rational> b = rational(base); b.has_value() && b->sign() > 0) {
      const std::optional<Integer> top = exact_root(b->numerator(), t->denominator());
      const std::optional<Integer> bottom = top ? exact_root(b->denominator(), t->denominator()) : std::nullopt;
      if (bottom.has_value()) {
        co_return co_await visit(&ExactExprs::power_step, this, number(*Rational::fraction(*top, *bottom)),
                                 number(Rational(t->numerator())), bits);
      }
    }
  }
  const std::optional<Rational> b = rational(base);
  if (b.has_value() && b->sign() < 0 && k.has_value()) { // (−q)^k = ±q^k, its sign by its form
    const XId magnitude = co_await visit(&ExactExprs::power_step, this, number(-*b), exponent, bits);
    co_return math::trailing_zeros(math::abs(*k)) == 0 ? neg(magnitude) : magnitude;
  }
  Budget within = ctx_.budget();
  within.number_bits = bits;
  const std::optional<std::uint64_t> exponentMagnitude =
      k.has_value() ? math::abs(*k).as_natural_at_most(std::numeric_limits<std::uint64_t>::max()) : std::nullopt;
  if (b.has_value() && exponentMagnitude.has_value()) {
    if (const std::optional<Rational> v = detail::power(*b, *k, within)) {
      // by squaring, each part as the denotation's integer power charges it (ExactEval.cpp): an index
      // used as a value reads its powers here
      const auto ops = [&](const Integer &part) {
        return detail::power_ops(part, part.bits() <= 1 ? SaturatingCount(1)
                                                        : SaturatingCount(*exponentMagnitude) * part.bits());
      };
      charge(ops(math::abs(b->numerator())) + ops(b->denominator()));
      co_return number(*v);
    }
  }
  if (nodes_[base.value].op == XOp::root && k.has_value()) {
    co_return root(nodes_[base.value].number * Rational(*k));
  }
  // (ω·b)^k = ω^k·b^k for a root of unity ω and an integer k: (√e·ω)^4 is −e², where the argument of the power as
  // written lies on the branch cut, undecided. Only ω comes out: a real product's power is kept, since 3^k as a number
  // costs its bits
  if (k.has_value() && nodes_[base.value].op == XOp::mul) {
    std::vector<XId> rest = nodes_[base.value].args; // a copy: building makes nodes
    const auto rootOf = [&](XId factor) { return nodes_[factor.value].op == XOp::root; };
    if (const auto found = std::ranges::find_if(rest, rootOf); found != rest.end()) {
      const XId unit = *found;
      rest.erase(found);
      const XId unit_power = co_await visit(&ExactExprs::power_step, this, unit, exponent, bits);
      co_return mul(unit_power, co_await visit(&ExactExprs::power_step, this, mul(rest), exponent, bits));
    }
  }
  const std::optional<std::int64_t> small = k.has_value() ? k->as_int64_safe_to_add() : std::nullopt;
  // Positive rational powers past the bit limit stay open. Negative powers keep their reciprocal form.
  const auto square = b && small.value_or(0) >= 0 ? std::nullopt : rational_square(base);
  if (square.has_value() && small.has_value()) {
    if (*small < 0) { // a negative power of a nonzero root: 1 / its positive power
      const XId one = number(Rational(1));
      co_return quotient(one, co_await visit(&ExactExprs::power_step, this, base, number(-Rational(*small)), bits));
    }
    // (±√t)^k = t^(k div 2)·(±√t)^(k mod 2)
    if (const std::optional<Rational> half = detail::power(square->first, Integer(*small / 2), within)) {
      co_return *small % 2 == 0 ? number(*half) : mul(number(*half), base);
    }
  }
  // (−x)^k = ±x^k for x > 0, a real base's sign by its form: (−e)² / e² is 1, an arccos no enclosure decides otherwise
  if (k.has_value() && closed(base) && decider().real_by_form(base) == Truth::yes &&
      less(base, number(Rational(0))) == Truth::yes) {
    const XId magnitude = co_await visit(&ExactExprs::power_step, this, neg(base), exponent, bits);
    co_return math::trailing_zeros(math::abs(*k)) == 0 ? neg(magnitude) : magnitude;
  }
  // exp(a)^t = exp(t·Log(exp a)) = exp(a·t) for a real a, whatever t: Log(exp a) is a (for a not real it is a less a
  // multiple of 2πi, and the power is kept). e^(log 2) is 2 by its form, where no decision read the power. An integer
  // power keeps its form (e², which the cases above read).
  if (!k.has_value() && nodes_[base.value].op == XOp::exp) {
    const XId a = nodes_[base.value].args[0]; // a copy: building makes nodes
    if (decider().real_by_form(a) == Truth::yes) {
      co_return exp(mul(a, exponent));
    }
  }
  co_return make(Node{.op = XOp::pow, .args = {base, exponent}});
}

// arccos of ±√t, t rational: reflected into arccos(√t) with t ≤ 1/2, its exact values folded (π/2, π/3, π/4, π/6, 0),
// so that arccos(√t) + arccos(√(1 − t)) = π/2 and arccos(a) + arccos(−a) = π hold by their form. Each reflection is a
// round: arccos(a) = l − arccos(b), its left part l (π or π/2) made before b is read, and the differences made from the
// innermost out once a round folds or keeps its arccos.
XId ExactExprs::acos(XId a) {
  const auto multiple_of_pi = [&](std::int64_t p, std::int64_t q) { return mul(number(frac(p, q)), pi()); };
  std::vector<XId> lefts; // the reflections' left parts, the outermost first
  XId value;
  while (true) {
    const std::optional<std::pair<Rational, int>> sq = rational_square(a);
    if (!sq.has_value()) {
      // arccos(−x) = π − arccos(x), the principal branch's at every x: one form of a reflected pair, so that
      // arccos(−L) + arccos(L) is π by its form (a loader's angles of log((i + 1)/(j + 1)) sum both)
      if (const std::optional<XId> b = negated_by_form(a)) {
        lefts.push_back(pi());
        a = *b;
        continue;
      }
      value = make(Node{.op = XOp::acos, .args = {a}});
      break;
    }
    const auto &[t, sign] = *sq;
    if (sign < 0) {
      lefts.push_back(pi());
      a = neg(a);
      continue;
    }
    if (t.is_zero()) {
      value = multiple_of_pi(1, 2);
    } else if (t == frac(1, 4)) {
      value = multiple_of_pi(1, 3);
    } else if (t == frac(1, 2)) {
      value = multiple_of_pi(1, 4);
    } else if (t == frac(3, 4)) {
      value = multiple_of_pi(1, 6);
    } else if (t == Rational(1)) {
      value = number(Rational(0));
    } else if (frac(1, 2) < t && !(Rational(1) < t)) {
      lefts.push_back(multiple_of_pi(1, 2));
      a = sqrt(number(Rational(1) - t));
      continue;
    } else { // t < 1/2 and none of the folded values; or outside [−1, 1], a complex value: kept
      value = make(Node{.op = XOp::acos, .args = {a}});
    }
    break;
  }
  for (const XId left : std::views::reverse(lefts)) {
    value = sub(left, value);
  }
  return value;
}

// arctan of a real value, odd, with the exact values at 0, ±1/√3, ±1 and ±√3 folded (0, π/6, π/4, π/3).
// NOLINTNEXTLINE(misc-no-recursion): two levels: one reflection to a positive argument
XId ExactExprs::atan(XId a) {
  const std::optional<std::pair<Rational, int>> sq = rational_square(a);
  if (!sq.has_value()) {
    return make(Node{.op = XOp::atan, .args = {a}});
  }
  const auto &[t, sign] = *sq;
  if (sign < 0) {
    return neg(atan(neg(a)));
  }
  const auto multiple_of_pi = [&](std::int64_t p, std::int64_t q) { return mul(number(frac(p, q)), pi()); };
  if (t.is_zero()) {
    return number(Rational(0));
  }
  if (t == frac(1, 3)) {
    return multiple_of_pi(1, 6);
  }
  if (t == Rational(1)) {
    return multiple_of_pi(1, 4);
  }
  if (t == Rational(3)) {
    return multiple_of_pi(1, 3);
  }
  return make(Node{.op = XOp::atan, .args = {a}});
}

// exp(q·π·i) is the root of unity of r = q/2; exp(0) = 1; exp(Σ c·log q) = Π q^c for rationals c and q > 0
// (exp(−log 12) is 1/12: a per-value loader's e^(−log k) are numbers).
XId ExactExprs::exp(XId a) {
  const Node &n = nodes_[a.value];
  if (n.op == XOp::number && n.number.is_zero()) {
    return number(Rational(1));
  }
  if (const std::optional<XId> powers = powers_of_logs(a)) {
    return *powers;
  }
  if (n.op == XOp::mul) { // q·π·i, its factors in order: the number, then π and the root of 1/4 by id
    Rational q(1);
    bool hasPi = false;
    bool hasI = false;
    bool other = false;
    for (const XId f : n.args) {
      const Node &m = nodes_[f.value];
      if (m.op == XOp::number) {
        q = m.number;
      } else if (m.op == XOp::pi && !hasPi) {
        hasPi = true;
      } else if (m.op == XOp::root && m.number == frac(1, 4) && !hasI) {
        hasI = true;
      } else {
        other = true;
      }
    }
    if (hasPi && hasI && !other) {
      return root(q * frac(1, 2));
    }
  }
  return make(Node{.op = XOp::exp, .args = {a}});
}

// The terms c·log a of e, c rational; nullopt where e has another term. The callers own the requirements on a.
std::optional<std::vector<std::pair<XId, Rational>>> ExactExprs::log_terms(XId e) const {
  const std::vector<XId> terms = nodes_[e.value].op == XOp::add ? nodes_[e.value].args : std::vector<XId>{e};
  std::vector<std::pair<XId, Rational>> out; // a and c
  out.reserve(terms.size());
  for (const XId term : terms) {
    const Node &t = nodes_[term.value];
    const bool scaled = t.op == XOp::mul && t.args.size() == 2 && nodes_[t.args[0].value].op == XOp::number;
    const Node &l = nodes_[(scaled ? t.args[1] : term).value];
    if (l.op != XOp::log) {
      return std::nullopt;
    }
    out.emplace_back(l.args[0], scaled ? nodes_[t.args[0].value].number : Rational(1));
  }
  return out;
}

std::optional<std::vector<std::pair<Rational, Rational>>> ExactExprs::logs_of(XId e) const {
  const auto terms = log_terms(e);
  if (!terms) {
    return std::nullopt;
  }
  std::vector<std::pair<Rational, Rational>> out;
  out.reserve(terms->size());
  for (const auto &[argument, coefficient] : *terms) {
    const auto q = rational(argument);
    if (!q || q->sign() <= 0) {
      return std::nullopt;
    }
    out.emplace_back(*q, coefficient);
  }
  return out;
}

// Π q^c where e is Σ c·log q (logs_of), else nullopt.
std::optional<XId> ExactExprs::powers_of_logs(XId e) {
  const std::optional<std::vector<std::pair<Rational, Rational>>> logs = logs_of(e);
  if (!logs.has_value()) {
    return std::nullopt;
  }
  std::vector<XId> factors;
  factors.reserve(logs->size());
  for (const auto &[q, c] : *logs) {
    factors.push_back(pow(number(q), number(c)));
  }
  return mul(factors);
}

XId ExactExprs::log(XId a) { return Traversal<XId>::run(visit(&ExactExprs::log_step, this, a)); }

Traversal<XId> ExactExprs::log_step(XId a) {
  const std::optional<Rational> x = rational(a);
  if (x.has_value() && (x->is_zero() || *x == Rational(1))) {
    co_return number(Rational(0)); // log 0 = 0, log 1 = 0
  }
  if (x.has_value() && x->sign() < 0) { // the principal branch: log(−q) = log q + i·π
    const XId magnitude = co_await visit(&ExactExprs::log_step, this, number(-*x));
    co_return add(magnitude, mul(imag(), pi()));
  }
  if (x.has_value() && *x < Rational(1)) { // log q = −log(1/q) for 0 < q < 1: one form, log(1/2) is −log 2
    co_return neg(
        co_await visit(&ExactExprs::log_step, this, number(*Rational::fraction(x->denominator(), x->numerator()))));
  }
  // log q^e = e·log r for the largest e that makes q > 1 a perfect power r^e, numerator and denominator alike: one form
  // of a value, so that log 2 / log 4 is 1/2 by its form. Each exponent is at least 1, so the gcd is the common one
  // (3/8 is no power: 1 and 3 give 1, not 8's 3). A power a program writes reaches it as its base (log_power below), so
  // its numbers are the program's own and their sums' (3^N + 2).
  if (x.has_value() && Rational(1) < *x) {
    const bool whole = x->denominator() == Integer(1);
    const detail::PerfectPower up = detail::perfect_power(x->numerator());
    const detail::PerfectPower down =
        whole ? detail::PerfectPower{.root = Integer(1), .exponent = 0, .ops = SaturatingCount(0)}
              : detail::perfect_power(x->denominator());
    charge(up.ops + down.ops);
    const std::uint64_t e = std::gcd(up.exponent, down.exponent); // 1/1 = 1^0: the numerator's alone
    if (e >= 2) {
      Integer top;
      Integer bottom;
      fmpz_pow_ui(top.raw(), up.root.raw(), up.exponent / e);
      fmpz_pow_ui(bottom.raw(), down.root.raw(), down.exponent / e);
      const XId times = number(Rational(Integer(static_cast<std::int64_t>(e))));
      co_return mul(times, co_await visit(&ExactExprs::log_step, this, number(*Rational::fraction(top, bottom))));
    }
  }
  if (nodes_[a.value].op == XOp::pow) {
    const XId base = nodes_[a.value].args[0]; // copies: building makes nodes
    const XId exponent = nodes_[a.value].args[1];
    if (const std::optional<XId> scaled = co_await visit(&ExactExprs::log_power_step, this, base, exponent)) {
      co_return *scaled;
    }
  }
  if (const XOp op = nodes_[a.value].op; op == XOp::mul || op == XOp::quotient || op == XOp::size) {
    if (const std::optional<XId> split = co_await visit(&ExactExprs::log_of_powers_step, this, a)) {
      co_return *split;
    }
  }
  // log max(x₁, …) = max(log x₁, …) where each x is at least 0 by its form and one is at least 1 at every point of the
  // domain (at_least_one, by its range): log increases on the positives, and an x = 0's log 0 = 0 is below the max's,
  // at least 0. A magnitude's bound log max(1, |lo|, |hi|) (Magnitude.cpp): log max(1, 3^N, 3^(N + 1)) is
  // max(0, N·log 3, (N + 1)·log 3), its powers never numbers. By the range, not a number 1 among the items: max drops
  // an item the range puts below another (max(1, 3^N, 3^(N + 1)) is max(3^N, 3^(N + 1))), and the item that drops the 1
  // is at least 1.
  if (nodes_[a.value].op == XOp::max) {
    const std::vector<XId> args = nodes_[a.value].args; // a copy: building makes nodes
    const bool one = std::ranges::any_of(args, [&](XId v) { return at_least_one(v); });
    if (one && std::ranges::all_of(args, [&](XId v) { return decider().nonnegative_by_form(v) == Truth::yes; })) {
      std::vector<XId> logs;
      logs.reserve(args.size());
      for (const XId v : args) {
        logs.push_back(co_await visit(&ExactExprs::log_step, this, v));
      }
      co_return max(logs);
    }
  }
  // log(e^y) = y for a real y, the principal branch's (log(exp(3)) is 3, so its floor is decided)
  if (nodes_[a.value].op == XOp::exp && decider().real_by_form(nodes_[a.value].args[0]) == Truth::yes) {
    co_return nodes_[a.value].args[0];
  }
  co_return make(Node{.op = XOp::log, .args = {a}});
}

// log b^t = t·log b for b ≥ 0 and t real by their forms: b^t = e^(t·log b), whose log is that real exponent (and log 0
// = 0 makes 0^t's both sides 0). Asked of the form, before the power is a number: log 3^N is N·log 3, a product at any
// N, where the number 3^N at N = 2^20 would have over a million bits.
std::optional<XId> ExactExprs::log_power(XId base, XId exponent) {
  return Traversal<std::optional<XId>>::run(visit(&ExactExprs::log_power_step, this, base, exponent));
}

Traversal<std::optional<XId>> ExactExprs::log_power_step(XId base, XId exponent) {
  if (decider().nonnegative_by_form(base) != Truth::yes || decider().real_by_form(exponent) != Truth::yes) {
    co_return std::nullopt;
  }
  const XId logarithm = co_await visit(&ExactExprs::log_step, this, base);
  co_return mul(exponent, logarithm);
}

// log Π bᵢ^tᵢ = Σ tᵢ·log bᵢ for each bᵢ > 0 and tᵢ real: each term is real, so their sum is the product's principal
// log. The factors: a positive number, a power of a base at least 0 by its form and decided nonzero, a size's monomial
// c·Π p^E of primes (3^N; 10^N is 2^N·5^N, 4^N is 2^(2N)), and products and quotients of those; any other factor leaves
// the log whole, and so does a product of no power (log 2π keeps its node). As log_power, on the form: log 6^N / 4^N is
// N·log 3 − N·log 2 at any N, without building (3/2)^N.
Traversal<std::optional<XId>> ExactExprs::log_of_powers_step(XId a) {
  std::vector<XId> terms;
  const std::optional<bool> power = co_await visit(&ExactExprs::log_terms_step, this, a, false, terms);
  if (!power.has_value() || !*power) {
    co_return std::nullopt;
  }
  co_return add(terms);
}

Traversal<std::optional<bool>> ExactExprs::log_terms_step(XId f, bool inverse, std::vector<XId> &terms) {
  const Node n = nodes_[f.value]; // a copy: building makes nodes
  if (n.op == XOp::number) {
    if (n.number.sign() <= 0) {
      co_return std::nullopt;
    }
    const XId exponent = number(Rational(1));
    const XId term = mul(exponent, co_await visit(&ExactExprs::log_step, this, f));
    terms.push_back(inverse ? neg(term) : term);
    co_return false; // a number is no power
  }
  if (n.op == XOp::mul) {
    bool power = false;
    for (const XId g : n.args) {
      const std::optional<bool> read = co_await visit(&ExactExprs::log_terms_step, this, g, inverse, terms);
      if (!read.has_value()) {
        co_return std::nullopt;
      }
      power = power || *read;
    }
    co_return power;
  }
  if (n.op == XOp::quotient) {
    const std::optional<bool> top = co_await visit(&ExactExprs::log_terms_step, this, n.args[0], inverse, terms);
    if (!top.has_value()) {
      co_return std::nullopt;
    }
    const std::optional<bool> bottom = co_await visit(&ExactExprs::log_terms_step, this, n.args[1], !inverse, terms);
    if (!bottom.has_value()) {
      co_return std::nullopt;
    }
    co_return *top || *bottom;
  }
  if (n.op == XOp::pow) {
    const XId b = n.args[0];
    if (decider().nonnegative_by_form(b) != Truth::yes || decider().real_by_form(n.args[1]) != Truth::yes ||
        !closed(b) || is_zero(b) != Truth::no) {
      co_return std::nullopt;
    }
    const XId term = mul(n.args[1], co_await visit(&ExactExprs::log_step, this, b));
    terms.push_back(inverse ? neg(term) : term);
    co_return true;
  }
  if (n.op != XOp::size) {
    co_return std::nullopt;
  }
  const std::span<const Term> monomial = ctx_.terms(PolyId(n.leaf));
  if (monomial.size() != 1 || monomial.front().coefficient.sign() <= 0) {
    co_return std::nullopt;
  }
  struct PrimePower {
    Integer prime;
    std::uint32_t times;
    PolyId exponent;
  };
  std::vector<PrimePower> primes; // read first: building may grow the context's tables
  for (const Factor &factor : ctx_.factors(monomial.front().monomial)) {
    const Symbol &s = ctx_.data(factor.symbol);
    if (s.kind != SymbolKind::power || !s.name.empty() || s.args.size() != 1) {
      co_return std::nullopt; // a parameter, or a parameter's power: no sign by its form
    }
    primes.push_back(PrimePower{.prime = s.prime, .times = factor.exponent, .exponent = s.args[0]});
  }
  const Rational c = monomial.front().coefficient;
  {
    const XId exponent = number(Rational(1));
    const XId base = number(c);
    const XId term = mul(exponent, co_await visit(&ExactExprs::log_step, this, base));
    terms.push_back(inverse ? neg(term) : term);
  }
  for (const PrimePower &p : primes) {
    const XId exponent = mul(number(Rational(Integer(std::int64_t{p.times}))), size_terms(p.exponent));
    const XId base = number(Rational(p.prime));
    const XId term = mul(exponent, co_await visit(&ExactExprs::log_step, this, base));
    terms.push_back(inverse ? neg(term) : term);
  }
  co_return true;
}

// p as Σ c·m over its terms, each monomial m a size of its own: so that like terms of two sizes collect (6^N / 4^N's
// exponents N and 2N give N·log 2 − 2N·log 2, −N·log 2, where 2N as one size is no multiple of N by its form); size(p)
// where a monomial is not rebuilt.
XId ExactExprs::size_terms(PolyId p) {
  struct Part {
    Rational coefficient;
    std::vector<Factor> factors;
  };
  std::vector<Part> parts; // read first: building grows the context's tables
  for (const Term &t : ctx_.terms(p)) {
    const std::span<const Factor> factors = ctx_.factors(t.monomial);
    parts.push_back(Part{.coefficient = t.coefficient, .factors = {factors.begin(), factors.end()}});
  }
  std::vector<XId> out;
  out.reserve(parts.size());
  for (const Part &part : parts) {
    std::optional<PolyId> monomial;
    for (const Factor &f : part.factors) {
      const std::expected<PolyId, Error> power = ctx_.pow(ctx_.symbol(f.symbol), f.exponent);
      const std::expected<PolyId, Error> product =
          power.has_value() && monomial.has_value() ? ctx_.mul(*monomial, *power) : power;
      if (!product.has_value()) {
        return size(p);
      }
      monomial = *product;
    }
    out.push_back(monomial.has_value() ? mul(number(part.coefficient), size(*monomial)) : number(part.coefficient));
  }
  return add(out);
}

namespace {

// Whether a node is real by its operation alone, its own conjugate: a number, π, a size (an index polynomial in the
// parameters), |a|, a max (of real values), a found modulus, and the integer counts (a width, trailing zeros, one bits,
// a mod, [e ≥ 1], a rotation's T or R count, a host's function of integers). So conj of an index's value is that value.
bool real_by_operation(const ExactExprs::Node &n) {
  static constexpr std::array kReal{XOp::number,   XOp::pi,     XOp::size,   XOp::abs,      XOp::max,
                                    XOp::found,    XOp::width,  XOp::tz,     XOp::popcount, XOp::mod,
                                    XOp::positive, XOp::tcount, XOp::rcount, XOp::call};
  return std::ranges::contains(kReal, n.op);
}

} // namespace

XId ExactExprs::conj(XId rootValue) {
  using Walk = TraversalFrame<XId, XId>;
  return Walk::run(rootValue, [this](XId a) -> Walk {
    if (const auto found = conjugates_.find(a.value); found != conjugates_.end()) {
      co_return found->second;
    }
    const Node &n = nodes_[a.value];
    XId out = a;
    if (n.op == XOp::root) {
      out = root(-n.number);
    } else if (n.op == XOp::add || n.op == XOp::mul) {
      std::vector<XId> parts;
      parts.reserve(n.args.size());
      for (const XId f : n.args) {
        parts.push_back(co_await f);
      }
      out = shared_sum(a)      ? make(Node{.op = XOp::add, .args = std::move(parts), .leaf = kSharedSum})
            : n.op == XOp::add ? add(parts)
                               : mul(parts);
    } else if (!real_by_operation(n) && !(n.op == XOp::sqrt && rational(n.args[0]).has_value())) {
      out = make(Node{.op = XOp::conj, .args = {a}});
    }
    conjugates_.memoize(a.value, out);
    co_return out;
  });
}

// The principal arg, in (−π, π]. A positive number's factor drops (arg 0 = 0 both ways). Else additive over a product:
// arg(Π fᵢ^kᵢ) ≡ Σ kᵢ·arg fᵢ (mod 2π) for nonzero fᵢ, each factor's angle exact by its form (angle_of below), the sum
// reduced in rationals where it is a rational multiple of π and else by the floor of (π − θ)/2π, decided by enclosures
// (exactly at an integer); the node kept where a factor's angle or that floor is not decided. So arg(2^(ik)) is
// k·log 2, and a loader's angles of 2^(ik), sums of their halves, cancel by their form; and arg((−1)·z^k) is
// π + k·arg z for an algebraic z at z's cost, never z^k's, whose turn in qqbar would cost work linear in k.
XId ExactExprs::arg(XId a) {
  for (;;) {
    const Node &n = nodes_[a.value];
    if (n.op == XOp::number) {
      return n.number.sign() < 0 ? pi() : number(Rational(0));
    }
    if (decider().nonnegative_by_form(a) == Truth::yes) { // arg 0 = 0 too
      return number(Rational(0));
    }
    if (n.op != XOp::mul) {
      break;
    }
    std::vector<XId> rest;
    rest.reserve(n.args.size());
    for (const XId factor : n.args) {
      // Positive radical scales, like positive rational scales, do not change the ray.
      const auto &scale = nodes_[factor.value];
      const auto square = scale.op == XOp::sqrt ? rational_square(factor) : std::nullopt;
      const bool positive =
          (scale.op == XOp::number && scale.number.sign() > 0) || (square && square->first > Rational(0));
      if (!positive) {
        rest.push_back(factor);
      }
    }
    if (rest.empty()) {
      return number(Rational(0));
    }
    if (rest.size() == n.args.size()) {
      break;
    }
    a = rest.size() == 1 ? rest.front() : make(Node{.op = XOp::mul, .args = std::move(rest)});
  }
  // an algebraic factor's turn (qqbar work of its degree) only where no enclosure keeps a off the real axis, where no
  // other procedure tells π from −π
  const bool near =
      closed(a) && arb_contains_zero(acb_imagref(decider().enclose(a, kEnclosureBits.front()).get())) != 0;
  if (const std::optional<Angle> angle = angle_of(a, near)) {
    if (const std::optional<Rational> none = rational(angle->rest); none && none->is_zero()) {
      const Rational &t = angle->turn; // mod 2, into (−1, 1]: t − 2·⌈(t − 1)/2⌉
      return mul(number(t + Rational(Integer(2) * floor(*divide(Rational(1) - t, Rational(2))))), pi());
    }
    const XId theta = add(mul(number(angle->turn), pi()), angle->rest);
    if (const std::optional<Integer> q = floor_of(quotient(sub(pi(), theta), mul(number(Rational(2)), pi())))) {
      return add(mul(number(angle->turn + Rational(Integer(2) * *q)), pi()), angle->rest);
    }
  }
  return make(Node{.op = XOp::arg, .args = {a}});
}

// A nonzero value's angle mod 2π as turn·π + rest, rest real by its form: a number's 0 or π; a root of unity's 2r; a
// product's, its factors' sum; an integer power's, k times its base's; a real base b of decided sign to a power t, the
// principal exp(t·(log|b| + iθ)) with θ = 0 or π, Im t·log|b| + Re t·θ; e^w's, Im w; a value at least 0 and nonzero, 0;
// a real value of a decided sign, 0 or π; an algebraic value's turn, near the axis (Algebraic::turn); nullopt for
// another value or a factor that may be 0.
std::optional<ExactExprs::Angle> ExactExprs::angle_of(XId f, bool near) {
  return Traversal<std::optional<Angle>>::run(visit(&ExactExprs::angle_step, this, f, near));
}

Traversal<std::optional<ExactExprs::Angle>> ExactExprs::angle_step(XId f, bool near) {
  const Node n = nodes_[f.value]; // a copy: building makes nodes
  const XId zero = number(Rational(0));
  if (n.op == XOp::number) {
    co_return n.number.is_zero() ? std::nullopt
                                 : std::optional(Angle{.turn = Rational(n.number.sign() < 0 ? 1 : 0), .rest = zero});
  }
  if (n.op == XOp::root) {
    co_return Angle{.turn = Rational(2) * n.number, .rest = zero};
  }
  if (n.op == XOp::mul) {
    Angle sum{.turn = Rational(0), .rest = zero};
    for (const XId g : n.args) {
      const std::optional<Angle> part = co_await visit(&ExactExprs::angle_step, this, g, near);
      if (!part) {
        co_return std::nullopt;
      }
      sum = Angle{.turn = sum.turn + part->turn, .rest = add(sum.rest, part->rest)};
    }
    co_return sum;
  }
  if (n.op == XOp::pow) {
    const XId b = n.args[0];
    const XId t = n.args[1];
    if (const std::optional<Rational> k = rational(t); k && k->is_integer()) {
      const std::optional<Angle> base = co_await visit(&ExactExprs::angle_step, this, b, near);
      co_return base ? std::optional(Angle{.turn = base->turn * *k, .rest = mul(number(*k), base->rest)})
                     : std::nullopt;
    }
    const XId origin = number(Rational(0));
    const Truth negative = decider().real_by_form(b) == Truth::yes ? less(b, origin) : Truth::unknown;
    if (negative == Truth::yes || (negative == Truth::no && less(origin, b) == Truth::yes)) {
      if (const std::optional<std::pair<XId, XId>> e = parts(t)) {
        // Im t·log|b|
        const XId spin =
            mul(e->second, co_await visit(&ExactExprs::log_step, this, negative == Truth::yes ? neg(b) : b));
        if (negative == Truth::no) {
          co_return Angle{.turn = Rational(0), .rest = spin};
        }
        if (const std::optional<Rational> re = rational(e->first)) {
          co_return Angle{.turn = *re, .rest = spin}; // Re t·π, its turn
        }
        co_return Angle{.turn = Rational(0), .rest = add(spin, mul(e->first, pi()))};
      }
    }
    co_return std::nullopt;
  }
  if (n.op == XOp::exp) { // e^w = e^(Re w)·e^(i·Im w)
    if (const std::optional<std::pair<XId, XId>> w = parts(n.args[0])) {
      co_return Angle{.turn = Rational(0), .rest = w->second};
    }
    co_return std::nullopt;
  }
  if (decider().nonnegative_by_form(f) == Truth::yes) {
    co_return closed(f) && is_zero(f) == Truth::no ? std::optional(Angle{.turn = Rational(0), .rest = zero})
                                                   : std::nullopt;
  }
  if (closed(f) && decider().real_by_form(f) == Truth::yes) { // −1 + 2^N by its sign, never by N's digits
    if (less(f, zero) == Truth::yes) {
      co_return Angle{.turn = Rational(1), .rest = zero};
    }
    if (less(zero, f) == Truth::yes) {
      co_return Angle{.turn = Rational(0), .rest = zero};
    }
  }
  if (near) {
    if (const std::optional<Rational> turn = algebraic().turn(f)) {
      co_return Angle{.turn = *turn, .rest = zero};
    }
  }
  co_return std::nullopt;
}

std::optional<PolyId> exponent_of_two(Context &ctx, PolyId p) {
  const std::span<const Term> terms = ctx.terms(p);
  if (ctx.sort(p) != Sort::index || terms.size() != 1 || terms.front().coefficient.sign() <= 0) {
    return std::nullopt;
  }
  const Integer &top = terms.front().coefficient.numerator();
  const Integer &bottom = terms.front().coefficient.denominator();
  const std::span<const Factor> factors = ctx.factors(terms.front().monomial);
  if (top != power2(trailing_zeros(top)) || bottom != power2(trailing_zeros(bottom)) || factors.size() != 1) {
    return std::nullopt;
  }
  const Symbol &s = ctx.data(factors.front().symbol);
  if (s.kind != SymbolKind::power || !s.name.empty() || s.prime != Integer(2) || s.args.size() != 1) {
    return std::nullopt;
  }
  // read before building, which may grow the context's tables
  PolyId exponent = s.args.front();
  const auto times = static_cast<std::int64_t>(factors.front().exponent);
  const auto shift = static_cast<std::int64_t>(trailing_zeros(top)) - static_cast<std::int64_t>(trailing_zeros(bottom));
  if (times != 1) {
    const std::expected<PolyId, Error> scaled = ctx.mul(ctx.constant(Rational(Integer(times))), exponent);
    if (!scaled) {
      return std::nullopt;
    }
    exponent = *scaled;
  }
  if (shift != 0) {
    const std::expected<PolyId, Error> shifted = ctx.add(exponent, ctx.constant(Rational(Integer(shift))));
    if (!shifted) {
      return std::nullopt;
    }
    exponent = *shifted;
  }
  return exponent;
}

// NOLINTNEXTLINE(misc-no-recursion): one more call at most: the folded size is a number or a size node, read as is
XId ExactExprs::width(XId m) {
  if (const std::optional<Integer> v = integer_of(rational(m))) {
    return number(Rational(Integer(static_cast<std::int64_t>(register_width(*v)))));
  }
  // a power past the bits budget read by its exponent, as a number would be: by m's ones (⌈log₂ m⌉ the lowest one's
  // place for a power of 2, else the highest's plus 1: w(2^N) at N = 2^32 is N, w(2^N − 1) is N), else by its ball
  if (const std::optional<std::vector<Run>> runs = ones(m)) {
    const bool power = runs->size() == 1 && runs->front().high - runs->front().low == Integer(1);
    return number(Rational(runs->empty() ? Integer(0) : power ? runs->front().low : runs->back().high));
  }
  if (const std::optional<Integer> k = ceil_log2(m)) {
    return number(Rational(*k));
  }
  // w(2^e) is e: the one spelling of the width of 2^e codes, whatever wrote the size (a register's extent read by any
  // writer), so that two counts of one register never read w(2^e) and e side by side. A size written as numbers and
  // sizes summed and multiplied (an extent as one more than its last value, 1 + (2^n - 1)) is read as the one size it
  // is: its width is that size's, in the same spelling.
  std::optional<PolyId> written = node(m).op == XOp::size ? std::optional(PolyId(node(m).leaf)) : std::nullopt;
  if (!written) {
    std::unordered_map<std::uint32_t, bool> known;
    if (sizes_alone(m, known)) {
      std::unordered_map<std::uint32_t, std::optional<PolyId>> made;
      written = size_polynomial(m, made);
    }
  }
  if (written) {
    if (const std::optional<PolyId> e = exponent_of_two(ctx_, *written)) {
      return size(*e);
    }
    if (node(m).op != XOp::size) {
      const XId one = size(*written);
      // a sum that folded to a number, or to a size this function reads by its form
      return node(one).op == XOp::size ? make(Node{.op = XOp::width, .args = {one}}) : width(one);
    }
  }
  return make(Node{.op = XOp::width, .args = {m}});
}

XId ExactExprs::mod(XId a, XId m) {
  const std::optional<Integer> x = integer_of(rational(a));
  const std::optional<Integer> y = integer_of(rational(m));
  if (x && y) {
    return number(Rational(denotation::mod(*x, *y)));
  }
  if (y && (*y == Integer(1) || *y == Integer(-1))) {
    return number(Rational(0));
  }
  if (closed(a) && closed(m)) { // a power past the bits budget, as a number would be:
    // modulo a number, by its residue (4^N mod 3 at N = 2^32 is 1)
    if (const std::optional<Integer> r = y && y->sign() > 0 ? residue(a, *y) : std::nullopt) {
      return number(Rational(*r));
    }
    // modulo an open power b^k of an integer b, a's terms c·b^e (c an integer, e ≥ k) leave, multiples of b^k: what
    // stays, r, is the residue where 0 ≤ r < b^k and r + b^k where −b^k ≤ r < 0 ((2^(2N) − 1) mod 2^N is 2^N − 1,
    // no digit of either built)
    const Node &power = node(m);
    const std::optional<Rational> base = power.op == XOp::pow ? rational(power.args[0]) : std::nullopt;
    const std::optional<Rational> k = power.op == XOp::pow ? rational(power.args[1]) : std::nullopt;
    if (base && base->is_integer() && Rational(1) < *base && k && k->is_integer() && k->sign() > 0) {
      const XId b = power.args[0]; // copies: building makes nodes
      const std::vector<XId> terms = node(a).op == XOp::add ? node(a).args : std::vector<XId>{a};
      std::vector<XId> kept;
      for (const XId t : terms) {
        const Node &n = node(t);
        const XId f = n.op == XOp::mul && n.args.size() == 2 && integer_of(rational(n.args[0])) ? n.args[1] : t;
        const std::optional<Rational> e =
            node(f).op == XOp::pow && node(f).args[0] == b ? rational(node(f).args[1]) : std::nullopt;
        if (!e || !e->is_integer() || *e < *k) {
          kept.push_back(t);
        }
      }
      if (kept.size() < terms.size()) {
        const XId r = add(kept);
        const XId zero = number(Rational(0));
        if (less(r, zero) == Truth::no && less(r, m) == Truth::yes) {
          return r;
        }
        if (less(r, zero) == Truth::yes && less(add(r, m), zero) == Truth::no) {
          return add(r, m);
        }
      }
    }
    // else a − m·⌊a/m⌋ where the quotient's floor is decided (−1 mod 2^N is 2^N − 1; a / 0 = 0 keeps a mod 0 = a)
    if (const std::optional<Integer> q = floor_of(quotient(a, m))) {
      return sub(a, mul(m, number(Rational(*q))));
    }
  }
  return make(Node{.op = XOp::mod, .args = {a, m}});
}

XId ExactExprs::tz(XId m) {
  if (const std::optional<Integer> v = integer_of(rational(m))) {
    return number(Rational(Integer(static_cast<std::int64_t>(trailing_zeros(*v)))));
  }
  if (closed(m)) { // a power past the bits budget read by its exponent (two_adic)
    if (const std::optional<TwoAdic> t = two_adic(m, 1); t && t->valuation.sign() >= 0) {
      return number(Rational(t->valuation));
    }
  }
  return make(Node{.op = XOp::tz, .args = {m}});
}

// An angle that reads a bound found by lowering (XOp::found) and no parameter has no class before the bound is given:
// R, the safe branch, so that the costs are bounds there (a fallback's are anyway). One that reads parameters too is
// decided at each target size, where the substitution may leave the bound out (an LCU's branch at a size where a
// part's α is 0: 2·arccos(√(0/S)) = π, whatever S), as pricing decides it from the values there, so both agree.
XId ExactExprs::tcount(XId angle) {
  if (closed(angle)) {
    return number(Rational(rotation(angle).rotation == Rotation::t ? 1 : 0));
  }
  if (reads_found(angle) && !reads_parameter(angle)) {
    return number(Rational(0));
  }
  return make(Node{.op = XOp::tcount, .args = {angle}});
}

XId ExactExprs::rcount(XId angle) {
  if (closed(angle)) {
    return number(Rational(rotation(angle).rotation == Rotation::r ? 1 : 0));
  }
  if (reads_found(angle) && !reads_parameter(angle)) { // decided at a target where it reads parameters (tcount)
    return number(Rational(1));
  }
  return make(Node{.op = XOp::rcount, .args = {angle}});
}

XId ExactExprs::positive(XId e) {
  if (const std::optional<Rational> v = rational(e)) {
    return number(Rational(Rational(1) <= *v ? 1 : 0));
  }
  if (closed(e)) { // a power past the bits budget, compared exactly (|2^N| at N = 2^25)
    if (const Truth below = less(e, number(Rational(1))); below != Truth::unknown) {
      return number(Rational(below == Truth::yes ? 0 : 1));
    }
  }
  return make(Node{.op = XOp::positive, .args = {e}});
}

std::uint32_t ExactExprs::registered(Registered entry) {
  for (std::size_t k = 0; k < functions_.size(); ++k) {
    if (functions_[k].name == entry.name) {
      // the first registration of a name stands; one of the other kind is the host's mistake:
      // a defined value would have been folded by an integer function's f
      if (static_cast<bool>(functions_[k].enclose) != static_cast<bool>(entry.enclose)) {
        // Only native host code can register functions, and the parser only looks up registrations by name.
        std::abort();
      }
      return static_cast<std::uint32_t>(k);
    }
  }
  functions_.push_back(std::move(entry));
  return static_cast<std::uint32_t>(functions_.size() - 1);
}

std::uint32_t ExactExprs::function(std::string name, Function f, Growth growth, ArgumentText argument_text) {
  return registered(Registered{
      .name = std::move(name), .f = std::move(f), .growth = growth, .enclose = {}, .argument_text = argument_text});
}

std::uint32_t ExactExprs::defined(std::string name, Enclose enclose) {
  return registered(
      Registered{.name = std::move(name), .f = {}, .growth = Growth::polylog, .enclose = std::move(enclose)});
}

std::optional<std::uint32_t> ExactExprs::registered(std::string_view name) const {
  for (std::size_t k = 0; k < functions_.size(); ++k) {
    if (functions_[k].name == name) {
      return static_cast<std::uint32_t>(k);
    }
  }
  return std::nullopt;
}

std::optional<RealBall> ExactExprs::defined_ball(XId c, long bits) const {
  const Node &n = nodes_[c.value];
  if (n.op != XOp::call || !functions_[n.leaf].enclose) {
    return std::nullopt;
  }
  std::vector<Integer> values;
  for (const XId a : n.args) {
    const std::optional<Integer> v = integer_of(rational(a));
    if (!v) {
      return std::nullopt;
    }
    values.push_back(*v);
  }
  return functions_[n.leaf].enclose(values, bits);
}

std::expected<XId, Error> ExactExprs::call(std::uint32_t function, std::span<const XId> args) {
  std::vector<Integer> values;
  for (const XId a : args) {
    const std::optional<Integer> v = integer_of(rational(a));
    if (!v) {
      break;
    }
    values.push_back(*v);
  }
  if (functions_[function].f && values.size() == args.size()) { // a defined real value stays as written
    auto key = std::pair(function, std::move(values));
    if (const auto found = calls_.find(key); found != calls_.end()) {
      return number(Rational(found->second));
    }
    // a copy: the function may build expressions, and with them register functions
    const Function f = functions_[function].f;
    MARBLE_TRY(done, f(key.second, ctx_)); // a fault: nothing kept, so the next call asks again
    if (done) {
      calls_.emplace(std::move(key), *done);
      return number(Rational(*done));
    }
    // nothing where the meter in force has refused: the function's work is past a budget, and the refusal names it
    // and the setting that raises it (a call left open would read as a value with no number, no budget named)
    if (const std::optional<Error> &refusal = ctx_.meter_refusal()) {
      return std::unexpected(*refusal);
    }
  }
  return make(Node{.op = XOp::call, .args = std::vector<XId>(args.begin(), args.end()), .leaf = function});
}

XId ExactExprs::popcount(XId m) {
  if (const std::optional<Integer> v = integer_of(rational(m))) {
    return number(Rational(Integer(static_cast<std::int64_t>(math::popcount(*v)))));
  }
  if (const std::optional<std::vector<Run>> runs = ones(m)) { // its runs' lengths (popcount(2^N − 1) is N)
    Integer total(0);
    for (const Run &r : *runs) {
      total += r.high - r.low;
    }
    return number(Rational(total));
  }
  return make(Node{.op = XOp::popcount, .args = {m}});
}

} // namespace marble::math
