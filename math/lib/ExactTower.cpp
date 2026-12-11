// Decides exactly whether a value of nested square roots is 0 (ExactExpr.h, radical_zero). The values are built from
// rationals, sums, products, quotients, natural powers and square roots of nonnegative values of the same kind, such
// as √(3 + 2√2). They live in a tower of quadratic extensions F₀ = Q ⊂ F₁ ⊂ … ⊂ F_k, F_i = F_(i−1)(g_i) with
// g_i² = d_i ∈ F_(i−1). An element is a sparse sum Σ c_S·g^S over Q, S a set of generators (bit i − 1 of a 64-bit
// mask stands for g_i). The product of two monomials is g^(SΔT) times the d_i of the generators in S∩T, taken
// recursively from the highest shared generator, whose d_i holds only lower ones; so k independent roots of rationals
// cost their terms, not 2^k coordinates.
//
// A root √x is adjoined only after deciding that x is not already a square y² in the field, by the quadratic formula
// on the highest generator g (x = a + b·g, d = g²): either b = 0 and a, or a/d, is a square in F_(k−1) (y = w·g in the
// second case); or b ≠ 0, N = a² − d·b² is a square s², and (a ± s)/2 is a square u² ≠ 0 (y = u + v·g, v = b/2u).
// This keeps each F_i a field and makes the zero test exact: an element is 0 exactly when it has no terms, and the
// expression's real value is the image of its element under the embedding sending each g_i to its positive root, an
// injective map of fields. A root's sign is read from balls of the element (arb), which exclude 0 at some precision
// since the element is nonzero. An element's terms are bounded by Budget::value_size, and every product of terms is
// charged to the meter (a step each, plus the fractions' limbs), each decision being a recipe of its own
// (detail::decided_within). Past its limit a decision answers unknown, the safe answer, never from a partial element.

#include "marble/math/TraversalFrame.h"

#include "ExactTower.h"

#include <algorithm>
#include <limits>
#include <set>

#include "Cost.h"
#include "Metered.h"

namespace marble::math {
namespace tower {

// Caps an element's terms for a decision over `nodes` operations: each operation is at most terms² products, and all
// of them fit the decision's limit (Budget::decision_steps), so a value too large fails as soon as an element passes
// the cap rather than after the limit is spent. The cap is also within Budget::value_size.
void Tower::decide(std::uint64_t nodes) {
  nodes_ = std::max<std::uint64_t>(nodes, 1);
  const std::uint64_t each = ctx_.budget().decision_steps / nodes_;
  terms_ = std::min<std::uint64_t>(ctx_.budget().value_size, detail::floor_sqrt(each));
}

std::optional<Elem> Tower::value(XId rootValue) {
  using Walk = TraversalFrame<XId, std::optional<Elem>>;
  return Walk::run(rootValue, [this](XId c) -> Walk {
    if (const auto found = memo_.find(c.value); found != memo_.end()) {
      co_return found->second;
    }
    const ExactExprs::Node &n = x_.node(c);
    std::optional<Elem> out;
    if (n.op == XOp::number) {
      out = constant(n.number);
    } else if (n.op == XOp::add) {
      out = Elem{};
      for (const XId a : n.args) {
        const std::optional<Elem> v = (co_await a);
        out = v ? within(add(*out, *v)) : std::nullopt;
        if (!out) {
          break;
        }
      }
    } else if (n.op == XOp::mul) {
      out = constant(Rational(1));
      for (const XId a : n.args) {
        const std::optional<Elem> v = (co_await a);
        out = v ? multiply(*out, *v) : std::nullopt;
        if (!out) {
          break;
        }
      }
    } else if (n.op == XOp::quotient) { // a / b, with a / 0 = 0
      const std::optional<Elem> a = (co_await n.args[0]);
      const std::optional<Elem> b = a ? (co_await n.args[1]) : std::nullopt;
      if (a && b && b->empty()) {
        out = Elem{};
      } else if (a && b) {
        const std::optional<Elem> inverse = invert(*b);
        out = inverse ? multiply(*a, *inverse) : std::nullopt;
      }
    } else if (n.op == XOp::pow) {
      const std::optional<Rational> k = x_.rational(n.args[1]);
      const std::optional<Elem> base = (co_await n.args[0]);
      const std::optional<std::int64_t> e = k && k->is_integer() && k->sign() >= 0
                                                ? k->numerator().as_int64_safe_to_add()
                                                : std::optional<std::int64_t>();
      if (base && e) {
        out = power(*base, *e);
      }
    } else if (n.op == XOp::sqrt) {
      const std::optional<Elem> v = (co_await n.args[0]);
      if (v) {
        out = root(*v);
      }
    }
    if (out) {
      memo_.emplace(c.value, *out);
    }
    co_return out;
  });
}

Elem Tower::add(Elem a, const Elem &b) {
  for (const auto &[m, q] : b) {
    Rational &at = a[m];
    at = at + q;
    if (at.is_zero()) {
      a.erase(m);
    }
  }
  return a;
}

Elem Tower::negated(Elem a) {
  for (auto &[m, q] : a) {
    q = -q;
  }
  return a;
}

Elem Tower::halved(Elem a) {
  for (auto &[m, q] : a) {
    q = q * *Rational::fraction(Integer(1), Integer(2));
  }
  return a;
}

bool Tower::fitsTerms(std::size_t terms) const {
  if (terms <= terms_) {
    return true;
  }
  const auto work = SaturatingCount(terms) * terms * nodes_;
  if (work.exceeds(ctx_.budget().decision_steps)) {
    (void)detail::meter_of(ctx_).work_refusal("an exact tower's terms", work);
  }
  return false;
}

std::optional<Elem> Tower::within(Elem a) const {
  return fitsTerms(a.size()) ? std::optional(std::move(a)) : std::nullopt;
}

// Charges the tower's optional exact work to the decision's recipe (a step per product plus the fractions' sizes);
// false past its limit.
bool Tower::charge(std::uint64_t pairs, std::uint64_t limbs) {
  return detail::meter_of(ctx_).spend_ops(detail::pair_ops(pairs, limbs), "a tower's products").has_value();
}

std::uint64_t Tower::limbsOf(const Elem &a) {
  std::uint64_t limbs = 1;
  for (const auto &[m, q] : a) {
    limbs = std::max<std::uint64_t>(limbs, detail::limbs(std::max(q.numerator_bits(), q.denominator_bits())));
  }
  return limbs;
}

// g^S·g^T: disjoint sets join; otherwise the highest shared g_i squares to d_i, which holds only lower generators, so
// the recursion ends
// NOLINTNEXTLINE(misc-no-recursion): each reduction drops the highest common bit of a 64-bit monomial.
std::optional<Elem> Tower::monomial(Mono s, Mono t) {
  if ((s & t) == 0) {
    return Elem{{s | t, Rational(1)}};
  }
  const auto key = std::pair{std::min(s, t), std::max(s, t)};
  if (const auto found = monomials_.find(key); found != monomials_.end()) {
    return found->second;
  }
  const unsigned i = static_cast<unsigned>(std::bit_width(s & t)) - 1;
  const Mono bit = Mono{1} << i;
  const std::optional<Elem> rest = monomial(s & ~bit, t & ~bit);
  const std::optional<Elem> out = rest ? multiply(gens_[i], *rest) : std::nullopt;
  if (out) {
    monomials_.emplace(key, *out);
  }
  return out;
}

// NOLINTNEXTLINE(misc-no-recursion): each repeated product of generators reduces their highest common bit (64 bits).
std::optional<Elem> Tower::multiply(const Elem &a, const Elem &b) {
  if (a.empty() || b.empty()) {
    return Elem{};
  }
  if (!charge(a.size() * b.size(), std::max(limbsOf(a), limbsOf(b)))) {
    return std::nullopt;
  }
  Elem out;
  for (const auto &[s, p] : a) {
    for (const auto &[t, q] : b) {
      const Rational c = p * q;
      if ((s & t) == 0) {
        Rational &at = out[s | t];
        at = at + c;
        if (at.is_zero()) {
          out.erase(s | t);
        }
        continue;
      }
      const std::optional<Elem> m = monomial(s, t);
      if (!m) {
        return std::nullopt;
      }
      for (const auto &[u, r] : *m) {
        Rational &at = out[u];
        at = at + c * r;
        if (at.is_zero()) {
          out.erase(u);
        }
      }
      if (!fitsTerms(out.size())) {
        return std::nullopt;
      }
    }
  }
  return within(std::move(out));
}

std::optional<Elem> Tower::power(const Elem &base, std::int64_t k) {
  // A rational's repeated squarings grow fast: p^(2^j) holds at least 2^j·(bits(p) − 1) bits, so their total cost is
  // checked against what the decision has left before any product is made, rather than spending the limit first.
  // Another element's powers need not grow so (a unit's coefficients grow with its largest conjugate, by less than
  // doubling bits), and charging each product by its operands' sizes before it is made (multiply) stops them.
  if (base.size() == 1 && base.begin()->first == Mono{0}) {
    const Rational &r = base.begin()->second;
    SaturatingCount bits(std::max(r.numerator_bits(), r.denominator_bits()) - 1);
    SaturatingCount ops(0);
    for (std::int64_t e = k; e > 1; e /= 2) {
      ops = ops + detail::pair_ops(SaturatingCount(1), detail::limbs(bits));
      bits = bits * 2;
    }
    const auto steps = ops.dividedBy(detail::kStepOps);
    if (steps.exceeds(detail::meter_of(ctx_).left())) {
      (void)detail::meter_of(ctx_).work_refusal("a tower's power", steps);
      return std::nullopt;
    }
  }
  std::optional<Elem> out = constant(Rational(1));
  std::optional<Elem> b = base;
  for (std::int64_t e = k; e > 0 && out && b; e /= 2) {
    if (e % 2 == 1) {
      out = multiply(*out, *b);
    }
    if (e > 1 && out) {
      b = multiply(*b, *b);
    }
  }
  return out && b ? out : std::nullopt;
}

// x = a + b·g_i for the highest generator i it holds: a without it, b with it
std::pair<Elem, Elem> Tower::split(const Elem &x, unsigned i) {
  const Mono bit = Mono{1} << i;
  Elem a;
  Elem b;
  for (const auto &[m, q] : x) {
    (m & bit ? b : a).emplace(m & ~bit, q);
  }
  return {a, b};
}

// b·g_i for b without g_i
Elem Tower::times(const Elem &b, unsigned i) {
  Elem out;
  for (const auto &[m, q] : b) {
    out.emplace(m | (Mono{1} << i), q);
  }
  return out;
}

// 1/(a + b·g) = (a − b·g)/N, N = a² − d·b² in the field below, nonzero because d is no square there
// NOLINTNEXTLINE(misc-no-recursion): the norm drops the highest of at most 63 generators.
std::optional<Elem> Tower::invert(const Elem &x) {
  const unsigned k = level(x);
  if (k == 0) {
    return constant(*divide(Rational(1), x.begin()->second));
  }
  const unsigned i = k - 1;
  const auto [a, b] = split(x, i);
  const std::optional<Elem> aa = multiply(a, a);
  const std::optional<Elem> bb = multiply(b, b);
  const std::optional<Elem> dbb = bb ? multiply(gens_[i], *bb) : std::nullopt;
  if (!aa || !dbb) {
    return std::nullopt;
  }
  const std::optional<Elem> inverse = invert(add(*aa, negated(*dbb)));
  const std::optional<Elem> low = inverse ? multiply(a, *inverse) : std::nullopt;
  const std::optional<Elem> high = inverse ? multiply(negated(b), *inverse) : std::nullopt;
  if (!low || !high) {
    return std::nullopt;
  }
  return add(*low, times(*high, i));
}

} // namespace tower

using tower::Elem;
using tower::Tower;

std::optional<bool> ExactExprs::tower_zero(XId c) const {
  if (const auto found = towerMemo_.find(c.value); found != towerMemo_.end()) {
    return found->second;
  }
  // A refusal is kept only where no budget cut it short (BudgetCuts): one a cut made, at the decision's own limits or
  // at those the meter around it left, depends on what was asked before (the tower is kept across decisions, so a later
  // question may find it built), and asked again with room it may be decided.
  const BudgetCuts cuts(ctx_);
  const std::optional<bool> answer = detail::decided_within(ctx_, [&] { return towerAnswer(c); });
  if (answer.has_value() || !cuts.seen()) {
    towerMemo_.emplace(c.value, answer);
  }
  return answer;
}

std::optional<bool> ExactExprs::towerAnswer(XId c) const {
  std::set<std::uint32_t> seen;
  std::vector<XId> pending{c};
  while (!pending.empty()) { // the expression's operations, each node once
    const XId at = pending.back();
    pending.pop_back();
    if (seen.insert(at.value).second) {
      pending.insert(pending.end(), node(at).args.begin(), node(at).args.end());
    }
  }
  for (const std::uint32_t id : seen) { // any operation outside the supported kind refuses before any tower work
    const Node &n = node(XId{id});
    bool supported =
        n.op == XOp::number || n.op == XOp::add || n.op == XOp::mul || n.op == XOp::quotient || n.op == XOp::sqrt;
    if (n.op == XOp::pow) {
      const std::optional<Rational> power = rational(n.args[1]);
      supported = power && power->is_integer() && power->sign() >= 0;
    }
    if (!supported) {
      return std::nullopt;
    }
  }
  if (!tower_) { // one tower for the compilation, so its generators, monomials and values are shared by all decisions
    tower_ = std::make_shared<Tower>(ctx_, *this);
  }
  static_cast<Tower *>(tower_.get())->decide(seen.size());
  const std::optional<Elem> v = static_cast<Tower *>(tower_.get())->value(c);
  return v.transform([](const Elem &a) { return a.empty(); });
}

} // namespace marble::math
