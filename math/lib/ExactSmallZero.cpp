// Tells whether a value whose series cancelled to its rest is 0 or has its lead past the rest (ExactSmall.h: Zeros).
// Expanding further reveals a sign only when the value is not 0, so two facts are used to tell the cases apart.
//
// First, a value built from rationals, open powers of them, sums, products, quotients, square roots, |·| and integer
// powers is algebraic, and if it is not 0 it is not below a bound read off its form: a constructive root separation
// bound for real algebraic expressions (Burnikel, Fleischer, Mehlhorn and Schirra, Algorithmica 27, 2000; Li and Yap).
// Write it A/B, A and B algebraic integers with every conjugate at most U and L in size, in a field of degree at most
// D = 2^s (s its distinct square roots). If A ≠ 0, its norm, the product of its D conjugates, is a nonzero integer, so
// |A| ≥ U^(−(D−1)) and |A/B| ≥ 1/(U^(D−1)·L). A rest below that bound proves the value 0; above it, the lead lies
// deeper. The bound holds whatever the exponents: t^k's k enters U and L as it enters the rest's top, so the order
// needed grows with the form, not with k.
//
// Second, a value adding rational multiples of angles to an algebraic one, A + Σ c_j·θ_j, each θ_j being
// arctan a = arg(1 + ia), arccos x = arg(x + i√(1 − x²)) or π = arg(−1) of an algebraic value, is 0 exactly where A is
// and the angles' sum is (Baker's theorem: an algebraic number plus a linear form in logarithms of algebraic numbers
// with algebraic coefficients is 0 only where the number is; Baker, Mathematika 13, 1966). The sum is 0 exactly where
// P = Π z_j^(d·c_j), d the coefficients' common denominator, is a positive real and the sum is within 2π/d of 0. The
// algebraic questions (is A 0, is P a positive real) are decided as the first fact decides them. If not 0, the value's
// lead lies deeper.

#include "marble/math/TraversalFrame.h"

#include "ExactSmall.h"

namespace marble::math::small {

namespace {

// ⌈log₂ n⌉ of a natural number; 0 for 0 and 1.
Integer ceil_log2(const Integer &n) {
  return n <= Integer(1) ? Integer(0) : Integer(static_cast<std::int64_t>((n - Integer(1)).bits()));
}

using Pair = std::pair<XId, XId>; // a complex value's real and imaginary parts

Pair times(ExactExprs &x, const Pair &a, const Pair &b) { // (a + bi)(c + di) = (ac − bd) + (ad + bc)i
  return {x.sub(x.mul(a.first, b.first), x.mul(a.second, b.second)),
          x.add(x.mul(a.first, b.second), x.mul(a.second, b.first))};
}

} // namespace

Zeros::Measure Zeros::sum(const Measure &a, const Measure &b) const { // over p^P·q^Q·B₁′B₂′, P and Q the larger
  const Integer ps = std::max(a.ps, b.ps);
  const Integer qs = std::max(a.qs, b.qs);
  const Integer left = a.upper + (ps - a.ps) * lp_ + (qs - a.qs) * lq_ + b.lower;
  const Integer right = b.upper + (ps - b.ps) * lp_ + (qs - b.qs) * lq_ + a.lower;
  return Measure{.upper = std::max(left, right) + Integer(1), .lower = a.lower + b.lower, .ps = ps, .qs = qs};
}

Zeros::Measure Zeros::product(const Measure &a, const Measure &b) {
  return Measure{.upper = a.upper + b.upper, .lower = a.lower + b.lower, .ps = a.ps + b.ps, .qs = a.qs + b.qs};
}

Zeros::Zeros(ExactExprs &x, const Rational &t, std::uint64_t halving)
    : x_(x), t_(t), lp_(ceil_log2(t.numerator())), lq_(ceil_log2(t.denominator())), halving_(halving) {}

const std::optional<Zeros::Measure> &Zeros::measure(XId c) {
  using Walk = TraversalFrame<XId, const std::optional<Measure> *>;
  return *Walk::run(c, [this](XId value) -> Walk {
    if (const auto found = measures_.find(value.value); found != measures_.end()) {
      co_return &found->second;
    }
    const ExactExprs::Node &n = x_.node(value);
    std::optional<Measure> out;
    const Integer zero(0);
    if (n.op == XOp::number) {
      out = Measure{.upper = ceil_log2(abs(n.number.numerator())),
                    .lower = ceil_log2(n.number.denominator()),
                    .ps = zero,
                    .qs = zero};
    } else if (n.op == XOp::add || n.op == XOp::mul) { // the operands' measures, folded pairwise
      out = *(co_await n.args.front());
      for (std::size_t i = 1; i < n.args.size() && out.has_value(); ++i) {
        const std::optional<Measure> &m = *(co_await n.args[i]);
        out = m ? std::optional(n.op == XOp::add ? sum(*out, *m) : product(*out, *m)) : std::nullopt;
      }
    } else if (n.op == XOp::quotient) { // A₁·B₂ over B₁·A₂ (a / 0 = 0 needs no lower bound)
      const std::optional<Measure> a = *(co_await n.args[0]);
      const std::optional<Measure> &b = *(co_await n.args[1]);
      if (a && b) {
        out = Measure{.upper = a->upper + denominator(*b), .lower = a->lower + b->upper, .ps = a->ps, .qs = a->qs};
      }
    } else if (n.op == XOp::sqrt) { // √(A/B) = √(AB) over B
      if (const std::optional<Measure> &m = *(co_await n.args[0])) {
        out = *m;
        out->upper = floor(*Rational::fraction(m->upper + denominator(*m) + Integer(1), Integer(2)));
      }
    } else if (n.op == XOp::abs) { // ±A over B, of a real value
      if (x_.is_real(n.args[0]) == Truth::yes) {
        out = *(co_await n.args[0]);
      }
    } else if (n.op == XOp::pow) {
      const std::optional<Rational> k = x_.rational(n.args[1]);
      const std::optional<Rational> base = x_.rational(n.args[0]);
      if (k && k->is_integer() && base) { // an open power t^e: p^e over q^e, or q^−e over p^−e
        const Integer e = *base == t_ ? k->numerator() : -k->numerator();
        out = e.sign() >= 0 ? Measure{.upper = e * lp_, .lower = zero, .ps = zero, .qs = e}
                            : Measure{.upper = -e * lq_, .lower = zero, .ps = -e, .qs = zero};
      } else if (k && k->is_integer()) {
        if (const std::optional<Measure> &m = *(co_await n.args[0])) {
          const Integer e = k->numerator(); // (A/B)^e, or B^−e over A^−e
          out = e.sign() >= 0 ? Measure{.upper = e * m->upper, .lower = e * m->lower, .ps = e * m->ps, .qs = e * m->qs}
                              : Measure{.upper = -e * denominator(*m), .lower = -e * m->upper, .ps = zero, .qs = zero};
        }
      }
    } // anything else: no algebraic value by its form
    co_return &measures_.emplace(value.value, std::move(out)).first->second;
  });
}

std::optional<Integer> Zeros::separation(XId c) {
  if (const auto found = separations_.find(c.value); found != separations_.end()) {
    return found->second;
  }
  std::optional<Integer> out;
  if (const std::optional<Measure> &m = measure(c)) {
    std::uint64_t roots = 0; // its distinct square roots: the field's degree at most 2^roots
    std::vector<XId> pending{c};
    std::set<std::uint32_t> seen;
    while (!pending.empty()) {
      const XId e = pending.back();
      pending.pop_back();
      if (seen.insert(e.value).second) {
        const ExactExprs::Node &n = x_.node(e);
        roots += n.op == XOp::sqrt ? 1 : 0;
        pending.insert(pending.end(), n.args.begin(), n.args.end());
      }
    }
    out = (power2(roots) - Integer(1)) * m->upper + denominator(*m);
  }
  return separations_.emplace(c.value, std::move(out)).first->second;
}

bool Zeros::linear(XId e, const Rational &scale, Angles &out) {
  struct Item {
    XId value;
    Rational coefficient;
  };
  using Walk = TraversalFrame<Item, bool>;
  return Walk::run(Item{.value = e, .coefficient = scale}, [&](Item item) -> Walk {
    const auto &[value, coefficient] = item;
    if (measure(value)) {
      out.algebraic.push_back(x_.mul(x_.number(coefficient), value));
      co_return true;
    }
    const ExactExprs::Node &n = x_.node(value);
    if (n.op == XOp::add) {
      for (const XId a : n.args) {
        if (!(co_await Item{.value = a, .coefficient = coefficient})) {
          co_return false;
        }
      }
      co_return true;
    }
    if (n.op == XOp::mul) { // a rational multiple of one term
      Rational factor(1);
      std::optional<XId> term;
      for (const XId a : n.args) {
        if (const std::optional<Rational> q = x_.rational(a)) {
          factor = factor * *q;
        } else if (term) {
          co_return false;
        } else {
          term = a;
        }
      }
      co_return term && (co_await Item{.value = *term, .coefficient = coefficient * factor});
    }
    if (n.op == XOp::quotient) {
      const std::optional<Rational> q = x_.rational(n.args[1]);
      co_return q && !q->is_zero() && (co_await Item{.value = n.args[0], .coefficient = *divide(coefficient, *q)});
    }
    const bool angle = n.op == XOp::pi || ((n.op == XOp::atan || n.op == XOp::acos) && measure(n.args[0]) &&
                                           x_.is_real(value) == Truth::yes);
    if (angle) {
      out.angles[value.value] = out.angles[value.value] + coefficient;
    }
    co_return angle;
  });
}

Truth Zeros::angles(XId c, Integer &winding) {
  if (const auto found = angles_.find(c.value); found != angles_.end()) {
    winding = found->second.second;
    return found->second.first;
  }
  Angles form;
  Truth out = Truth::unknown;
  winding = Integer(1);
  if (linear(c, Rational(1), form) && !form.angles.empty()) {
    for (const auto &[angle, k] : form.angles) {
      winding = lcm(winding, k.denominator());
    }
    // P = Π z^m: z the angle's point, its conjugate where m < 0, by squaring
    Pair product{x_.number(Rational(1)), x_.number(Rational(0))};
    for (const auto &[angle, k] : form.angles) {
      const ExactExprs::Node &n = x_.node(XId{angle});
      const XId one = x_.number(Rational(1));
      Pair z = n.op == XOp::pi     ? Pair{x_.number(Rational(-1)), x_.number(Rational(0))}
               : n.op == XOp::atan ? Pair{one, n.args[0]}
                                   : Pair{n.args[0], x_.sqrt(x_.sub(one, x_.mul(n.args[0], n.args[0])))};
      const Integer m = k.numerator() * divexact(winding, k.denominator());
      if (m.sign() < 0) {
        z.second = x_.neg(z.second);
      }
      for (Integer e = abs(m); e > Integer(0); e = floor(*Rational::fraction(e, Integer(2)))) {
        if (bit(e, 0)) {
          product = times(x_, product, z);
        }
        if (e > Integer(1)) {
          z = times(x_, z, z);
        }
      }
    }
    const Truth algebraic = x_.is_zero(x_.add(form.algebraic));
    const Truth imaginary = x_.is_zero(product.second);
    const Truth positive = imaginary == Truth::yes ? x_.less(x_.number(Rational(0)), product.first) : Truth::unknown;
    const bool sumZero = imaginary == Truth::yes && positive == Truth::yes; // the angles' sum ≡ 0 mod 2π/d
    const bool sumNonzero = imaginary == Truth::no || (imaginary == Truth::yes && positive == Truth::no);
    out = algebraic == Truth::no || sumNonzero ? Truth::no
          : algebraic == Truth::yes && sumZero ? Truth::yes
                                               : Truth::unknown;
  }
  angles_.emplace(c.value, std::pair(out, winding));
  return out;
}

Cancelled Zeros::cancelled(XId c, const Rational &rho, const Integer &top) {
  if (const std::optional<Integer> s = separation(c)) {
    return below(rho, top, *s, halving_) ? Cancelled::zero : Cancelled::deeper;
  }
  Integer winding(1);
  switch (angles(c, winding)) {
  case Truth::no: // not 0 (Baker): its lead lies deeper
    return Cancelled::deeper;
  case Truth::yes: // a multiple of 2π/d, so 0 once the rest is below 4/d < 2π/d
    return below(rho, top, ceil_log2(winding) - Integer(2), halving_) ? Cancelled::zero : Cancelled::deeper;
  case Truth::unknown:
    break;
  }
  return Cancelled::open;
}

} // namespace marble::math::small
