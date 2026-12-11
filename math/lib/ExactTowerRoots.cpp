// Square roots and signs in the tower (ExactTower.h). A square root is found in the current field when x is a square
// there, and otherwise √x is adjoined as a new generator; an element's sign is read from balls of rising precision.

#include <limits>
#include <utility>

#include <flint/fmpq.h>

#include "Cost.h"
#include "ExactDecider.h"
#include "ExactTower.h"

namespace marble::math::tower {

void set(arb_t out, const Rational &r, std::int64_t bits) {
  fmpq_t q;
  fmpq_init(q);
  fmpz_set(fmpq_numref(q), r.numerator().raw());
  fmpz_set(fmpq_denref(q), r.denominator().raw());
  arb_set_fmpq(out, q, bits);
  fmpq_clear(q);
}

// a y with y² = x in F_level (outer nullopt: past the budgets; inner nullopt: x is no square there)
// NOLINTNEXTLINE(misc-no-recursion): each branch descends one of at most 63 generator levels.
std::optional<std::optional<Elem>> Tower::squareRoot(const Elem &x, unsigned lvl) {
  if (x.empty()) {
    return std::optional<Elem>(Elem{});
  }
  if (lvl == 0) {
    const Rational &r = x.begin()->second;
    if (r.sign() < 0 || fmpz_is_square(r.numerator().raw()) == 0 || fmpz_is_square(r.denominator().raw()) == 0) {
      return std::optional<Elem>();
    }
    Integer p;
    Integer q;
    fmpz_sqrt(p.raw(), r.numerator().raw());
    fmpz_sqrt(q.raw(), r.denominator().raw());
    return std::optional(constant(*Rational::fraction(p, q)));
  }
  const unsigned i = lvl - 1;
  const auto [a, b] = split(x, i);
  const Elem &d = gens_[i];
  if (b.empty()) { // a ∈ F_(lvl−1): a square there, or d times one (y = w·g)
    std::optional<std::optional<Elem>> direct = squareRoot(a, lvl - 1);
    if (!direct) {
      return std::nullopt;
    }
    if (direct->has_value()) {
      return direct;
    }
    const std::optional<Elem> dInverse = invert(d);
    const std::optional<Elem> q = dInverse ? multiply(a, *dInverse) : std::nullopt;
    if (!q) {
      return std::nullopt;
    }
    const std::optional<std::optional<Elem>> w = squareRoot(*q, lvl - 1);
    if (!w) {
      return std::nullopt;
    }
    return w->has_value() ? std::optional(std::optional(times(**w, i))) : std::optional<Elem>();
  }
  const std::optional<Elem> aa = multiply(a, a);
  const std::optional<Elem> bb = multiply(b, b);
  const std::optional<Elem> dbb = bb ? multiply(d, *bb) : std::nullopt;
  if (!aa || !dbb) {
    return std::nullopt;
  }
  const std::optional<std::optional<Elem>> s = squareRoot(add(*aa, negated(*dbb)), lvl - 1);
  if (!s) {
    return std::nullopt;
  }
  if (!s->has_value()) {
    return std::optional<Elem>();
  }
  for (const bool plus : {true, false}) {
    const Elem t = halved(add(a, plus ? **s : negated(**s)));
    const std::optional<std::optional<Elem>> u = squareRoot(t, lvl - 1);
    if (!u) {
      return std::nullopt;
    }
    if (!u->has_value() || (*u)->empty()) {
      continue;
    }
    const std::optional<Elem> uInverse = invert(**u);
    const std::optional<Elem> v = uInverse ? multiply(halved(b), *uInverse) : std::nullopt;
    if (!v) {
      return std::nullopt;
    }
    return std::optional(std::optional(add(**u, times(*v, i))));
  }
  return std::optional<Elem>();
}

// the ball of an element at `bits`: Σ c_S Π g_i, each g_i the positive root of d_i's ball
// NOLINTNEXTLINE(misc-no-recursion): a generator uses only lower bits of the 64-bit monomial.
void Tower::ball(arb_t out, const Elem &x, std::int64_t bits) {
  arb_zero(out);
  Ball term;
  for (const auto &[m, q] : x) {
    set(term.get(), q, bits);
    for (unsigned i = 0; i < level(m); ++i) {
      if ((m >> i) & 1U) {
        arb_mul(term.get(), term.get(), generator(i, bits), bits);
      }
    }
    arb_add(out, out, term.get(), bits);
  }
}

// g_i's ball at `bits`, computed once and cached
// NOLINTNEXTLINE(misc-no-recursion): a radicand uses only earlier generators of the 64-bit monomial.
arb_t &Tower::generator(unsigned i, std::int64_t bits) {
  const auto key = std::pair{i, bits};
  if (const auto found = values_.find(key); found != values_.end()) {
    return found->second->get();
  }
  auto value = std::make_unique<Ball>();
  ball(value->get(), gens_[i], bits);
  arb_sqrt(value->get(), value->get(), bits);
  return values_.emplace(key, std::move(value)).first->second->get();
}

// The sign of a nonzero element's value, from its ball at the enclosures' precisions and then growing by their ratio
// up to Budget::number_bits, each ball charged to the decision (its terms' products at that precision). A nonzero value
// is separated from 0 at some precision, so nullopt only means the bits or the decision's limit ran out.
std::optional<int> Tower::sign(const Elem &a) {
  const std::int64_t ratio = kEnclosureBits[1] / kEnclosureBits[0];
  for (std::int64_t bits = kEnclosureBits.front(); std::cmp_less_equal(bits, ctx_.budget().number_bits);
       bits *= ratio) {
    if (!charge(a.size() * (1 + level(a)), detail::limbs(static_cast<std::uint64_t>(bits)))) {
      return std::nullopt;
    }
    Ball v;
    ball(v.get(), a, bits);
    if (arb_is_positive(v.get()) != 0) {
      return 1;
    }
    if (arb_is_negative(v.get()) != 0) {
      return -1;
    }
  }
  return std::nullopt;
}

// √x for the value x ≥ 0: an element of the field already, or the generator adjoined after deciding it is no square
std::optional<Elem> Tower::root(const Elem &x) {
  if (x.empty()) {
    return Elem{};
  }
  const std::optional<int> s = sign(x);
  if (!s || *s < 0) {
    return std::nullopt; // a negative value has no real root, and an undecided sign no decision
  }
  const std::optional<std::optional<Elem>> y = squareRoot(x, static_cast<unsigned>(gens_.size()));
  if (!y) {
    return std::nullopt;
  }
  if (y->has_value()) {
    const std::optional<int> t = sign(**y);
    if (!t) {
      return std::nullopt;
    }
    return *t > 0 ? **y : negated(**y);
  }
  if (gens_.size() + 1 >= std::numeric_limits<Mono>::digits) {
    return std::nullopt;
  }
  gens_.push_back(x);
  return Elem{{Mono{1} << (gens_.size() - 1), Rational(1)}};
}

} // namespace marble::math::tower
