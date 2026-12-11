// A sum of products of square roots of rationals decided 0 by its form (ExactExpr.h, radical_zero): values such as
// 15/2·√3·(27/2·√2 + 72·√3) and 3·√3·(180·√3 + 135/4·√2), equal, whose difference no ball tells apart from 0. The
// value, made of rationals, sums, products, quotients by rationals, natural powers and square roots of nonnegative
// rationals, is written Σ_S q_S·√(Π_{i∈S} b_i) over a coprime basis b of its radicands (each a numerator times its
// denominator), none a square: refined by gcds, so no number is factored.
// Each b_i is a square times a square-free s_i > 1, the s_i pairwise coprime as the b_i are, so the products Π_{i∈S}
// s_i are distinct square-free numbers and their roots linearly independent over Q: the value is 0 exactly where every
// q_S is.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <limits>
#include <map>
#include <ranges>

#include <flint/fmpz.h>

#include "Cost.h"
#include "ExactDecider.h"
#include "Metered.h"
#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using Key = std::vector<std::uint32_t>; // a root's basis indices, ascending
using Form = std::map<Key, Rational>;

class Radicals {
public:
  Radicals(const ExactExprs &x, const Budget &budget) : x_(x), budget_(budget) {}

  // The radicands of c's square roots, gathered; false where c is not of the kind written above.
  bool gather(XId c) {
    using Walk = TraversalFrame<XId, bool>;
    return Walk::run(c, [this](XId value) -> Walk {
      if (!seen_.insert(value.value).second) {
        co_return true;
      }
      const ExactExprs::Node &n = x_.node(value);
      if (n.op == XOp::number) {
        co_return true;
      }
      if (n.op == XOp::add || n.op == XOp::mul) {
        for (const XId child : n.args) {
          if (!(co_await child)) {
            co_return false;
          }
        }
        co_return true;
      }
      if (n.op ==
          XOp::quotient) { // a divisor of one root (value·√b) inverts in the form; the form decides whether it is one
        co_return (co_await n.args[0]) && (co_await n.args[1]);
      }
      if (n.op == XOp::pow) {
        const std::optional<Rational> k = x_.rational(n.args[1]);
        co_return k.has_value() && k->denominator() == Integer(1) && k->sign() >= 0 && (co_await n.args[0]);
      }
      if (n.op == XOp::sqrt) {
        const std::optional<Rational> r = x_.rational(n.args[0]);
        if (!r.has_value() || r->sign() < 0) {
          co_return false;
        }
        if (r->sign() > 0) {
          refine(r->numerator() * r->denominator());
        }
        co_return true;
      }
      co_return false;
    });
  }

  // c's form; nullopt past the budget (terms past its nodes, a coefficient past its bits).
  std::optional<Form> form(XId c) {
    using Walk = TraversalFrame<XId, std::optional<Form>>;
    return Walk::run(c, [this](XId value) -> Walk {
      if (const auto found = memo_.find(value.value); found != memo_.end()) {
        co_return found->second;
      }
      const ExactExprs::Node &n = x_.node(value);
      std::optional<Form> out;
      if (n.op == XOp::number) {
        out = n.number.is_zero() ? Form{} : Form{{Key{}, n.number}};
      } else if (n.op == XOp::add) {
        out = Form{};
        for (const XId a : n.args) {
          const std::optional<Form> f = (co_await a);
          out = f ? sum(*out, *f) : std::nullopt;
          if (!out) {
            co_return std::nullopt;
          }
        }
      } else if (n.op == XOp::mul) {
        out = Form{{Key{}, Rational(1)}};
        for (const XId a : n.args) {
          const std::optional<Form> f = (co_await a);
          out = f ? product(*out, *f) : std::nullopt;
          if (!out) {
            co_return std::nullopt;
          }
        }
      } else if (n.op == XOp::quotient) { // a / b, with a / 0 = 0: b one term value·√k inverts as √k / (value·Π k),
                                          // else no form
        const std::optional<Form> f = (co_await n.args[0]);
        const std::optional<Form> d = (co_await n.args[1]);
        if (!d || !f) {
          co_return std::nullopt;
        }
        if (d->empty()) {
          out = Form{};
        } else if (d->size() == 1) {
          const auto &[key, q] = *d->begin();
          Rational scale = q;
          for (const std::uint32_t i : key) {
            scale = scale * Rational(basis_[i]);
          }
          out = product(*f, Form{{key, *Rational::fraction(scale.denominator(), scale.numerator())}});
        } else {
          co_return std::nullopt;
        }
      } else if (n.op == XOp::pow) {
        std::optional<Form> base = (co_await n.args[0]);
        const std::optional<Rational> power = x_.rational(n.args[1]); // gathered: a natural number
        const std::optional<std::uint64_t> k =
            power ? power->numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max()) : std::nullopt;
        if (!base || !k) {
          co_return std::nullopt;
        }
        out = Form{{Key{}, Rational(1)}};
        for (std::uint64_t e = *k; e > 0; e /= 2) { // by squaring; past the budget no form (a partial one)
          if (e % 2 == 1) {
            out = product(*out, *base);
            if (!out) {
              co_return std::nullopt;
            }
          }
          if (e > 1) {
            base = product(*base, *base);
            if (!base) {
              co_return std::nullopt;
            }
          }
        }
      } else if (n.op == XOp::sqrt) {
        const std::optional<Rational> r = x_.rational(n.args[0]); // gathered: a rational at least 0
        out = r ? root(*r) : std::nullopt;
      }
      if (out) {
        memo_.emplace(value.value, *out);
      }
      co_return out;
    });
  }

private:
  // b gets n's part: the pairwise coprime basis of every radicand so far (a pair with a common factor g is split into g
  // and the quotients, until all are coprime).
  void refine(const Integer &n) {
    std::vector<Integer> pending{n};
    while (!pending.empty()) {
      const Integer v = std::move(pending.back());
      pending.pop_back();
      if (v == Integer(1)) {
        continue;
      }
      const auto shared = std::ranges::find_if(basis_, [&](const Integer &b) { return gcd(b, v) != Integer(1); });
      if (shared == basis_.end()) {
        basis_.push_back(v);
        continue;
      }
      const Integer b = std::move(*shared); // out of the basis before its place is erased
      basis_.erase(shared);
      const Integer g = gcd(b, v);
      pending.insert(pending.end(), {g, divexact(b, g), divexact(v, g)});
    }
  }

  // √r = √(n·d)/d over the basis: each b_i's exponent e_i in n·d gives b_i^⌊e_i/2⌋ outside and √b_i inside where e_i is
  // odd (√b_i itself where b_i is a square).
  std::optional<Form> root(const Rational &r) {
    if (r.is_zero()) {
      return Form{};
    }
    Integer m = r.numerator() * r.denominator();
    Rational outside = *Rational::fraction(Integer(1), r.denominator());
    Key inside;
    for (std::uint32_t i = 0; i < basis_.size(); ++i) {
      std::uint64_t e = 0;
      while (divides(basis_[i], m)) {
        m = divexact(m, basis_[i]);
        ++e;
      }
      for (std::uint64_t k = 0; k < e / 2; ++k) {
        outside = outside * Rational(basis_[i]);
      }
      if (e % 2 == 1) {
        if (fmpz_is_square(basis_[i].raw()) != 0) {
          Integer s;
          fmpz_sqrt(s.raw(), basis_[i].raw());
          outside = outside * Rational(s);
        } else {
          inside.push_back(i);
        }
      }
    }
    if (m != Integer(1)) {
      return std::nullopt; // never: the basis covers every radicand gathered
    }
    return within(Form{{inside, outside}});
  }

  std::optional<Form> sum(Form a, const Form &b) {
    for (const auto &[key, q] : b) {
      Rational &at = a[key];
      at = at + q;
      if (at.is_zero()) {
        a.erase(key);
      }
    }
    return within(std::move(a));
  }

  // √(Π_S b)·√(Π_T b) = Π_{S∩T} b · √(Π_{S Δ T} b); refused before it is made where its terms could pass the budget,
  // and charged to the decision as the tower charges its pairs, so a large power of a sum of radicals is metered.
  std::optional<Form> product(const Form &a, const Form &b) {
    const auto limbs = [](const Form &f) {
      return std::ranges::fold_left(f | std::views::values, std::uint64_t{1}, [](std::uint64_t m, const Rational &q) {
        return std::max(m, detail::limbs(std::max(q.numerator_bits(), q.denominator_bits())));
      });
    };
    if (a.size() > budget_.value_size / std::max<std::size_t>(b.size(), 1) ||
        !detail::meter_of(x_.context())
             .spend_ops(detail::pair_ops(a.size() * b.size(), std::max(limbs(a), limbs(b))), "a radicals' product")
             .has_value()) {
      return std::nullopt;
    }
    Form out;
    for (const auto &[s, p] : a) {
      for (const auto &[t, q] : b) {
        Key key;
        std::ranges::set_symmetric_difference(s, t, std::back_inserter(key));
        Rational c = p * q;
        Key both;
        std::ranges::set_intersection(s, t, std::back_inserter(both));
        for (const std::uint32_t i : both) {
          c = c * Rational(basis_[i]);
        }
        Rational &at = out[key];
        at = at + c;
        if (at.is_zero()) {
          out.erase(key);
        }
        if (out.size() > budget_.value_size) {
          return std::nullopt;
        }
      }
    }
    return within(std::move(out));
  }

  [[nodiscard]] std::optional<Form> within(Form f) const {
    if (f.size() > budget_.value_size) {
      return std::nullopt;
    }
    for (const auto &[key, q] : f) {
      if (q.numerator_bits() > budget_.number_bits || q.denominator_bits() > budget_.number_bits) {
        return std::nullopt;
      }
    }
    return f;
  }

  const ExactExprs &x_;
  const Budget &budget_;
  std::set<std::uint32_t> seen_;
  std::vector<Integer> basis_;
  std::map<std::uint32_t, Form> memo_;
};

} // namespace

std::optional<bool> ExactExprs::radical_zero(XId c) {
  Radicals radicals(*this, ctx_.budget());
  if (!radicals.gather(c)) {
    return tower_zero(c); // a root of a sum, or a quotient by an irrational: the tower (ExactTower.cpp)
  }
  // the form a recipe of its own (detail::decided_within), and the tower another: a quotient by a sum of roots, or a
  // form past its budgets or its limit, goes to the tower, which decides what it can carry
  const std::optional<Form> f = detail::decided_within(ctx_, [&] { return radicals.form(c); });
  return f ? std::optional(f->empty()) : tower_zero(c);
}

} // namespace marble::math
