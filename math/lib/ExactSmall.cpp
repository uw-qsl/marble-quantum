// The sign of a closed real value that reads powers r^k of one positive rational r ≠ 1 kept open (pow_open: numbers of
// more bits than the enclosures read), by its expansion in t = min(r, 1/r) < 1 (ExactExpr.h, small_sign;
// ExactSmall.h): a sum of terms c·t^e, each c a closed value reading no open power, e an integer of any size, and a
// bound ρ·t^E on the rest, E above every term's e. The sign is the leading cluster's; a value whose terms all cancel is
// 0 where its rest falls below what a value of its form can be without being 0, or its lead lies past the rest
// (ExactSmallZero.cpp), and the expansion goes on to more powers until one of them decides. So a geometric family's
// angles at r^(2^i) cost the same at every i, where deciding them through the tower of square roots would build
// r^(2^i), a number of 2^i bits.

#include "ExactSmall.h"
#include "ExactDecider.h"
#include "Metered.h"

namespace marble::math {

namespace {

// Whether c reads an open power, each node's answer kept in `open`; t, every open power's base or its inverse below 1,
// none (`two`) where two differ or one is no positive rational ≠ 1.
bool reads_open(ExactExprs &x, XId c, std::map<std::uint32_t, bool> &open, std::optional<Rational> &t, bool &two) {
  using Frame = TraversalFrame<XId, bool>;
  return Frame::run(c, [&](XId value) -> Frame {
    if (const auto found = open.find(value.value); found != open.end()) {
      co_return found->second;
    }
    const ExactExprs::Node &n = x.node(value);
    bool out = false;
    if (const std::optional<Rational> r = n.op == XOp::pow ? x.rational(n.args[0]) : std::nullopt;
        r && x.rational(n.args[1])) {
      std::optional<Rational> s;
      if (r->sign() > 0 && !(*r == Rational(1))) {
        s = *r < Rational(1) ? *r : *divide(Rational(1), *r);
      }
      two = two || !s || (t && !(*t == *s));
      t = s;
      out = true;
    }
    for (const XId a : n.args) {
      out = (co_await a) || out;
    }
    open.emplace(value.value, out);
    co_return out;
  });
}

} // namespace

std::optional<int> ExactExprs::small_sign(XId c) {
  if (const auto found = decider().small.find(c.value); found != decider().small.end()) {
    return found->second;
  }
  if (!closed(c) || decider().real_by_form(c) != Truth::yes) {
    return std::nullopt;
  }
  std::map<std::uint32_t, bool> open;
  std::optional<Rational> t;
  bool two = false;
  if (!reads_open(*this, c, open, t, two) || two || !t) {
    return std::nullopt; // no open power of a rational, or two bases
  }
  // the least m with t^m ≤ 1/2, within the enclosures' bits
  std::uint64_t halving = 1;
  for (Rational p = *t; p > *Rational::fraction(Integer(1), Integer(2)); ++halving) {
    p = p * *t;
    if (p.numerator_bits() + p.denominator_bits() > static_cast<std::uint64_t>(kEnclosureBits.back())) {
      return std::nullopt;
    }
  }
  // a recipe of its own: more powers while they make progress (a cluster the rest outweighs, a cancellation whose
  // rest is still above its bound), until a lead or a proved 0 decides
  small::Shared shared{
      .x = *this, .t = *t, .halving = halving, .open = std::move(open), .zeros = small::Zeros(*this, *t, halving)};
  const std::optional<std::optional<int>> out = detail::decided(ctx_, [&]() -> std::optional<int> {
    for (std::uint64_t order = 1;; order *= 2) {
      small::Small expansion(shared, order);
      const std::optional<small::Series> s = expansion.expand(c);
      const small::LeadAnswer l = s ? expansion.lead(*s, Rational(1)) : small::LeadAnswer::none(small::Stop::open);
      switch (l.is()) {
      case small::LeadAnswer::Is::found:
        return l.found().sign;
      case small::LeadAnswer::Is::zero:
        return 0; // its terms cancelled exactly (2·t^(−N) − t^(−N − 1): only their cluster sums), or its rest fell
                  // below its bound
      case small::LeadAnswer::Is::none:
        break;
      }
      if (!expansion.deeper() || detail::meter_of(ctx_).exhausted()) {
        return std::nullopt;
      }
    }
  });
  if (out) { // an answer, or none the expansion can give; one its limit stopped is not kept
    decider().small.emplace(c.value, *out);
  }
  return out.value_or(std::nullopt);
}

} // namespace marble::math
