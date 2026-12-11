// A closed value's real and imaginary parts (ExactExpr.h: parts), real expressions built by its form, and a value in
// real operations by them (real_form): |z| = √(re² + im²), arg z = ±arccos(re/|z|) by im's decided sign, max as its
// largest decided item, a complex form of a real value as its real part. Exact: each rewrite is an identity, and a
// sign or an order it needs is decided by the enclosures or the node is kept.

#include <format>
#include <map>

#include "ExactDecider.h"
#include "Metered.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {

namespace {

using Parts = std::pair<XId, XId>;

// The sign of a real value: −1, 0, 1, or nullopt where not decided.
std::optional<int> sign(ExactExprs &x, XId v) {
  if (x.is_zero(v) == Truth::yes) {
    return 0;
  }
  const Truth negative = x.less(v, x.number(Rational(0)));
  if (negative == Truth::unknown) {
    return std::nullopt;
  }
  return negative == Truth::yes ? -1 : 1;
}

// |z| = √(re² + im²).
XId modulus(ExactExprs &x, const Parts &p) { return x.sqrt(x.add(x.mul(p.first, p.first), x.mul(p.second, p.second))); }

// arg z: ±arccos(re/|z|) by im's sign; 0 or π where im is 0, by re's (arg 0 = 0); nullopt where a sign it needs is not
// decided.
std::optional<XId> argument(ExactExprs &x, const Parts &p) {
  const std::optional<int> s = sign(x, p.second);
  if (!s.has_value()) {
    return std::nullopt;
  }
  if (*s == 0) {
    const std::optional<int> r = sign(x, p.first);
    return r.has_value() ? std::optional(*r < 0 ? x.pi() : x.number(Rational(0))) : std::nullopt;
  }
  const XId a = x.acos(x.quotient(p.first, modulus(x, p)));
  // arccos(re/|z|) where it folds to a multiple of π; else twice the arctan of im over |z| + |re| (π less that, for
  // re < 0): the same angle, well conditioned at any magnitude, where arccos of a ball that holds ±1 (a small angle,
  // or one near π, such as an angle at e^(−2^99)) has no value.
  const std::optional<int> r = sign(x, p.first);
  if (r.has_value() && *r != 0 && !x.multiple_of_pi(a).has_value()) {
    const XId m = modulus(x, p);
    const XId half =
        x.atan(x.quotient(x.mul(x.number(Rational(*s)), p.second), x.add(m, x.mul(x.number(Rational(*r)), p.first))));
    const XId turn = x.mul(x.number(Rational(2)), half); // the angle from the nearer real axis
    const XId magnitude = *r > 0 ? turn : x.sub(x.pi(), turn);
    return *s > 0 ? magnitude : x.neg(magnitude);
  }
  return *s > 0 ? a : x.neg(a);
}

} // namespace

std::optional<std::pair<XId, XId>> ExactExprs::parts(XId z) {
  std::map<std::uint32_t, std::optional<Parts>> memo;
  const XId zero = number(Rational(0));
  using Frame = TraversalFrame<XId, std::optional<Parts>>;
  return Frame::run(z, [&](XId c) -> Frame {
    if (const auto found = memo.find(c.value); found != memo.end()) {
      co_return found->second;
    }
    std::optional<Parts> out;
    const Node n = nodes_[c.value];
    std::vector<Parts> args;
    if (decider().real_by_form(c) == Truth::yes) {
      out = Parts{c, zero};
    } else {
      if (n.op == XOp::add || n.op == XOp::mul || n.op == XOp::quotient || n.op == XOp::conj || n.op == XOp::exp ||
          n.op == XOp::log || n.op == XOp::sqrt) {
        for (const XId child : n.args) {
          const auto part = co_await child;
          if (!part) {
            memo.emplace(c.value, std::nullopt);
            co_return std::nullopt;
          }
          args.push_back(*part);
        }
      }
      if (n.op == XOp::root) { // e^(2πir)
        const XId t = mul(number(n.number * Rational(2)), pi());
        out = Parts{cos(t), sin(t)};
      } else if (n.op == XOp::add) {
        std::vector<XId> re;
        std::vector<XId> im;
        for (const Parts &p : args) {
          re.push_back(p.first);
          im.push_back(p.second);
        }
        out = Parts{add(re), add(im)};
      } else if (n.op == XOp::mul) {
        Parts acc{number(Rational(1)), zero};
        for (const Parts &p : args) { // (a + bi)(c + di) = (ac − bd) + (ad + bc)i
          acc = Parts{sub(mul(acc.first, p.first), mul(acc.second, p.second)),
                      add(mul(acc.first, p.second), mul(acc.second, p.first))};
        }
        out = acc;
      } else if (n.op == XOp::quotient) { // a/b = a·conj(b)/|b|², 0 where b is 0 (as a / 0 = 0)
        const auto &[ar, ai] = args[0];
        const auto &[br, bi] = args[1];
        const XId norm = add(mul(br, br), mul(bi, bi));
        out = Parts{quotient(add(mul(ar, br), mul(ai, bi)), norm), quotient(sub(mul(ai, br), mul(ar, bi)), norm)};
      } else if (n.op == XOp::conj) {
        out = Parts{args[0].first, neg(args[0].second)};
      } else if (n.op == XOp::exp) { // e^(a + bi) = e^a·(cos b + i sin b)
        const XId e = exp(args[0].first);
        out = Parts{mul(e, cos(args[0].second)), mul(e, sin(args[0].second))};
      } else if (n.op == XOp::log) { // log z = log|z| + i·arg z (log 0 = 0: |0| = 0 and arg 0 = 0)
        if (const std::optional<XId> a = argument(*this, args[0])) {
          out = Parts{log(modulus(*this, args[0])), *a};
        }
      } else if (n.op == XOp::sqrt) { // of a real value whose sign is decided: √a, 0 or i·√(−a); of a + bi with b's
                                      // sign decided, b ≠ 0, the principal √((|z| + a)/2) + i·sgn(b)·√((|z| − a)/2)
        if (is_zero(args[0].second) == Truth::yes) {
          if (const std::optional<int> s = sign(*this, args[0].first)) {
            out = *s > 0 ? Parts{sqrt(args[0].first), zero} : Parts{zero, *s < 0 ? sqrt(neg(args[0].first)) : zero};
          }
        } else {
          if (const std::optional<int> s = sign(*this, args[0].second); s.has_value() && *s != 0) {
            const XId m = modulus(*this, args[0]);
            const XId half = number(*Rational::fraction(Integer(1), Integer(2)));
            const XId im = sqrt(mul(half, sub(m, args[0].first)));
            out = Parts{sqrt(mul(half, add(m, args[0].first))), *s > 0 ? im : neg(im)};
          }
        }
      } else if (n.op == XOp::pow) { // z^k, k an integer: |z|^k·(cos kθ + i sin kθ)
        const std::optional<Rational> k = rational(n.args[1]);
        std::optional<Parts> base = co_await n.args[0];
        if (k.has_value() && k->is_integer() && base.has_value()) {
          if (const std::optional<XId> a = argument(*this, *base)) {
            const XId r = pow(modulus(*this, *base), n.args[1]);
            const XId t = mul(number(*k), *a);
            out = Parts{mul(r, cos(t)), mul(r, sin(t))};
          }
        } else if (const std::optional<int> s = base.has_value() && is_zero(base->second) == Truth::yes
                                                    ? sign(*this, base->first)
                                                    : std::nullopt;
                   s.has_value() && *s != 0) {
          // b^(a + ci) for a real b = r·e^(iθ), r = |b| and θ = 0 or π, the principal power:
          // exp((a + ci)(log r + iθ)) = r^a·e^(−cθ)·(cos(aθ + c log r) + i sin(aθ + c log r)); (−8)^(1/3) = 1 + i√3
          if (std::optional<Parts> e = co_await n.args[1]; e.has_value()) {
            const XId r = *s > 0 ? base->first : neg(base->first);
            const XId theta = *s > 0 ? zero : pi();
            const XId modulus = mul(pow(r, e->first), exp(neg(mul(e->second, theta))));
            const XId t = add(mul(e->first, theta), mul(e->second, log(r)));
            out = Parts{mul(modulus, cos(t)), mul(modulus, sin(t))};
          }
        } else if (base && is_zero(base->second) == Truth::no) {
          // z = r exp(iθ) is nonzero. For w = c + di, z^w = exp(w (log r + iθ)).
          const auto theta = argument(*this, *base);
          const auto exponent = co_await n.args[1];
          if (theta && exponent) {
            const XId logRadius = log(modulus(*this, *base));
            const auto [cReal, cImaginary] = *exponent;
            const XId radius = exp(sub(mul(cReal, logRadius), mul(cImaginary, *theta)));
            const XId angle = add(mul(cReal, *theta), mul(cImaginary, logRadius));
            out = Parts{mul(radius, cos(angle)), mul(radius, sin(angle))};
          }
        }
      } // else a real operation of a value not real by its form, or a size or scalar left: not read
    }
    memo.emplace(c.value, out);
    co_return out;
  });
}

// Each |z|, arg z and max by z's parts, a complex form of a real value by its real part, each node once (memo); a node
// whose part's sign or order is not decided kept as written, and memoized so only where no budget cut that decision
// short.
std::expected<XId, Error> ExactExprs::real_form(XId c) {
  std::map<std::uint32_t, XId> &memo = realForms_;
  const auto realPart = [&](XId e) -> std::optional<XId> {
    if (decider().real_by_form(e) == Truth::yes) {
      return std::nullopt;
    }
    const std::optional<Parts> p = parts(e); // e itself is no progress
    return p.has_value() && p->first != e && is_zero(p->second) == Truth::yes ? std::optional(p->first) : std::nullopt;
  };
  using Frame = TraversalFrame<XId, std::expected<XId, Error>>;
  return Frame::run(c, [&](XId e) -> Frame {
    if (const auto found = memo.find(e.value); found != memo.end()) {
      co_return found->second;
    }
    MARBLE_CO_RETURN_IF_ERROR(detail::meter_of(ctx_).spend(1, "a value's real form"));
    const BudgetCuts cuts(ctx_); // a form kept as written for a decision a budget cut short is made again
    const Node n = nodes_[e.value];
    XId out = e;
    std::optional<XId> rewritten;
    if (n.op == XOp::max) { // the largest item, where each comparison is decided
      XId top = n.args.front();
      bool decided = true;
      for (const XId a : n.args) {
        const Truth below = less(top, a);
        decided = decided && below != Truth::unknown;
        top = below == Truth::yes ? a : top;
      }
      rewritten = decided ? std::optional(top) : std::nullopt;
    } else if (n.op == XOp::abs || n.op == XOp::arg) {
      if (const std::optional<Parts> p = parts(n.args[0]); p.has_value()) {
        if (n.op == XOp::arg) {
          rewritten = argument(*this, *p);
        } else if (is_zero(p->second) != Truth::yes) {
          rewritten = modulus(*this, *p);
        } else if (const std::optional<int> s = sign(*this, p->first); s.has_value()) {
          rewritten = *s < 0 ? neg(p->first) : p->first; // |re|
        }
      }
    } else if (const std::optional<XId> re = realPart(e)) {
      rewritten = re;
    }
    if (n.op == XOp::call) {
      // A call is real by its form and kept as written, its arguments not read: integers (a host function's), or
      // a list of angles (walsh_angle's: a value of the angles' values, which their real forms keep)
    } else if (rewritten.has_value()) {
      // Its parts may hold what needs writing too.
      MARBLE_CO_TRY(written, co_await *rewritten);
      out = written;
    } else if (!n.args.empty()) {
      std::vector<XId> args;
      bool changed = false;
      for (const XId a : n.args) {
        MARBLE_CO_TRY(written, co_await a);
        changed = changed || written != a;
        args.push_back(written);
      }
      if (changed) {
        MARBLE_CO_TRY(built, rebuilt(n, args, e));
        out = built;
      }
    }
    if (!cuts.seen()) {
      memo.emplace(e.value, out);
    }
    co_return out;
  });
}

} // namespace marble::math
