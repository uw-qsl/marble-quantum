// Two values equal as polynomials over the rationals in formal indeterminates (ExactExpr.h, formally_equal): each is
// expanded, products distributed over sums, over the indeterminates that are its nodes of no arithmetic (√r of any
// radicand, π, a root of unity, a size, an arccos, an exponential, a rational power, …), a monomial's powers of one
// base merged as the arithmetic merges a written product's (merge_powers_of_one_base: √w·√w = w, e^a·e^b = e^(a + b),
// 2^(1/3)·2^(2/3) = 2, so (π + e²)(π − e²) − (π² − e⁴) and (2^(1/3) + 1)³ − 3·2^(2/3) − 3·2^(1/3) − 3 expand to 0) and
// its roots of integers into one. Every rule is an identity, so equal expansions are equal values;
// unequal ones say nothing. It decides what selection asks most where the enclosures cannot: one α reached by two
// routes, a sum of products distributed one way and the other (½√5·S + ¼√t·S against ½(√5 + ½√t)·S, S and √t nested
// roots), which the difference's zero test leaves undecided past its tower's degree. Each value's expansion is the
// decider's, kept by node; terms or a monomial past the budget's nodes or a coefficient past its bits give none
// (kept), and so does a comparison past its limit, each comparison a recipe of its own (detail::decided_within; not
// kept: another comparison may expand it).
//
// A value as a fraction of two such polynomials (formally_zero_over): the expansion alone takes a quotient by anything
// but a rational number as one indeterminate, so (π² − 1)/(π − 1) − (π + 1) expands to no 0 and no ball separates it
// from 0. Over the divisors the decider has decided are not 0 a quotient is cross-multiplied, a / b = (n_a·d_b) /
// (d_a·n_b), and a sum is put over one denominator; a denominator is a product of numerators of values decided not 0
// and of other denominators, so its value is never 0, and the value is 0 exactly where its numerator's is: a
// numerator that expands to 0 is a value that is 0. A divisor decided 0 makes its quotient 0 (a / 0 = 0), one
// undecided leaves its quotient an indeterminate, as before.

#include <algorithm>
#include <iterator>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Cost.h"
#include "ExactDecider.h"
#include "ExactTower.h"
#include "Metered.h"
#include "Store.h"
#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

using Key = FormalForm::key_type;
using Form = std::optional<FormalForm>;

using Fraction = std::optional<FormalFraction>;

bool reads(const ExactExprs &x, XId expression, XId value) {
  std::vector<XId> pending{expression};
  std::unordered_set<std::uint32_t> visited;
  while (!pending.empty()) {
    const XId at = pending.back();
    pending.pop_back();
    if (at == value) {
      return true;
    }
    if (visited.insert(at.value).second) {
      const auto &args = x.node(at).args;
      pending.insert(pending.end(), args.begin(), args.end());
    }
  }
  return false;
}

class Expansion {
public:
  // Charged to the comparison's recipe (formally_equal), its limit its own and its steps the meter's around it, so
  // that a series of comparisons is bounded by the work budget like everything else.
  Expansion(ExactExprs &x, std::map<std::uint32_t, Form> &memo) : x_(x), memo_(memo), budget_(x.context().budget()) {}
  // The same, for a value's fraction over the divisors this decision has asked: `asked` says of each whether it is 0,
  // and `fractions` keeps each node's fraction for the decision.
  Expansion(ExactExprs &x, std::map<std::uint32_t, Form> &memo, const std::unordered_map<std::uint32_t, Truth> &asked,
            std::map<std::uint32_t, Fraction> &fractions)
      : Expansion(x, memo) {
    asked_ = &asked;
    fractions_ = &fractions;
  }

  // c's expansion, kept by node; none past a budget: past the comparison's limit, not kept (the cut is the
  // comparison's, not the form's), else kept (a term past the nodes, a coefficient past the bits: so at every limit)
  const Form &form(XId c) { return *Traversal<const Form *>::run(marble::visit(&Expansion::expand, this, c)); }
  // c as a fraction over the decision's divisors, kept by node for the decision (a divisor undecided for one decision
  // may be decided for the next); none past a budget
  const Fraction &fraction(XId c) {
    return *Traversal<const Fraction *>::run(marble::visit(&Expansion::expandFraction, this, c));
  }

private:
  Traversal<const Form *> expand(XId c) {
    if (const auto found = memo_.find(c.value); found != memo_.end()) {
      co_return &found->second;
    }
    Form out = co_await marble::visit(&Expansion::build, this, c);
    if (!out && cut_) {
      co_return &none_;
    }
    co_return &memo_.emplace(c.value, std::move(out)).first->second;
  }

  Traversal<Form> build(XId c) {
    const ExactExprs::Node &n = x_.node(c); // the arena a deque: a reference survives building (merged's roots)
    if (n.op == XOp::number) {
      co_return n.number.is_zero() ? FormalForm{} : FormalForm{{Key{}, n.number}};
    }
    if (n.op == XOp::add) {
      FormalForm out;
      for (const XId a : n.args) {
        const Form &f = *(co_await marble::visit(&Expansion::expand, this, a));
        if (!f || !accumulate(out, *f, Rational(1))) {
          co_return std::nullopt;
        }
      }
      co_return out;
    }
    if (n.op == XOp::mul) {
      Form out = FormalForm{{Key{}, Rational(1)}};
      for (const XId a : n.args) {
        const Form &f = *(co_await marble::visit(&Expansion::expand, this, a));
        out = f ? co_await marble::visit(&Expansion::product, this, *out, *f) : std::nullopt;
        if (!out) {
          co_return std::nullopt;
        }
      }
      co_return out;
    }
    if (n.op == XOp::quotient) { // a / b, a / 0 = 0: by a rational b, else the quotient an indeterminate
      const Form &d = *(co_await marble::visit(&Expansion::expand, this, n.args[1]));
      if (d && d->empty()) {
        co_return FormalForm{};
      }
      if (d && d->size() == 1 && d->begin()->first.empty()) {
        const Form &f = *(co_await marble::visit(&Expansion::expand, this, n.args[0]));
        FormalForm out;
        if (!f || !accumulate(out, *f,
                              *Rational::fraction(d->begin()->second.denominator(), d->begin()->second.numerator()))) {
          co_return std::nullopt;
        }
        co_return out;
      }
      co_return indeterminate(c);
    }
    if (n.op == XOp::pow) { // a natural power by squaring, at most the budget's nodes (a monomial's length); another
                            // an indeterminate
      const std::optional<Rational> k = x_.rational(n.args[1]);
      if (k && k->is_integer() && x_.rational(n.args[0])) {
        co_return indeterminate(c); // a number's power kept open (pow_open): its number is never built, (2^N − 1)²
                                    // expands in 2^N whatever N
      }
      const std::optional<std::uint64_t> e =
          k && k->denominator() == Integer(1) ? k->numerator().as_natural_at_most(budget_.value_size) : std::nullopt;
      if (!e) { // its whole part out, as the powers of one base merge (2^(4/3) is 2·2^(1/3)); else an indeterminate
        std::vector<XId> alone{c};
        const std::vector<XId> parts = x_.merge_powers_of_one_base(alone, ExactExprs::Repeats::kept);
        if (!alone.empty()) {
          co_return indeterminate(c);
        }
        Form out = FormalForm{{Key{}, Rational(1)}};
        for (const XId part : parts) {
          const Form &f = *(co_await marble::visit(&Expansion::expand, this, part));
          out = f ? co_await marble::visit(&Expansion::product, this, *out, *f) : std::nullopt;
          if (!out) {
            co_return std::nullopt;
          }
        }
        co_return out;
      }
      const Form &base = *(co_await marble::visit(&Expansion::expand, this, n.args[0]));
      if (!base) {
        co_return std::nullopt;
      }
      co_return co_await marble::visit(&Expansion::power, this, *base, *e);
    }
    co_return indeterminate(c);
  }

  // f^exponent by squaring; none past the budget
  Traversal<Form> power(const FormalForm &f, std::uint64_t exponent) {
    Form base = f;
    Form out = one();
    for (std::uint64_t left = exponent; left > 0 && out && base; left /= 2) {
      if (left % 2 == 1) {
        out = co_await marble::visit(&Expansion::product, this, *out, *base);
      }
      if (left > 1 && out) {
        base = co_await marble::visit(&Expansion::product, this, *base, *base);
      }
    }
    if (!base) {
      co_return std::nullopt;
    }
    co_return out;
  }

  Traversal<const Fraction *> expandFraction(XId c) {
    if (const auto found = fractions_->find(c.value); found != fractions_->end()) {
      co_return &found->second;
    }
    Fraction out = co_await marble::visit(&Expansion::buildFraction, this, c);
    if (!out && cut_) {
      co_return &noFraction_; // the comparison's limit, not the form's: not kept
    }
    co_return &fractions_->emplace(c.value, std::move(out)).first->second;
  }

  // a·b: numerators and denominators multiplied
  Traversal<Fraction> times(const FormalFraction &a, const FormalFraction &b) {
    Form above = co_await marble::visit(&Expansion::product, this, a.numerator, b.numerator);
    if (!above) {
      co_return std::nullopt;
    }
    Form below = co_await marble::visit(&Expansion::product, this, a.denominator, b.denominator);
    if (!below) {
      co_return std::nullopt;
    }
    co_return FormalFraction{.numerator = std::move(*above), .denominator = std::move(*below)};
  }

  // The number c with n = c·d, where there is one: the fraction n/d is then c.
  static std::optional<Rational> multiple(const FormalForm &n, const FormalForm &d) {
    if (n.size() != d.size() || d.empty()) {
      return std::nullopt;
    }
    const Rational &first = n.begin()->second;
    const Rational &under = d.begin()->second;
    auto b = d.begin();
    for (auto a = n.begin(); a != n.end(); ++a, ++b) {
      if (a->first != b->first || a->second * under != first * b->second) {
        return std::nullopt;
      }
    }
    const int sign = under.numerator().sign();
    const std::expected<Rational, Error> c =
        Rational::fraction(Integer(sign) * first.numerator() * under.denominator(),
                           Integer(sign) * first.denominator() * under.numerator());
    return c.has_value() ? std::optional<Rational>(*c) : std::nullopt;
  }
  // a / b for b ≠ 0
  static std::optional<Rational> ratio(const Rational &a, const Rational &b) {
    const int sign = b.numerator().sign();
    const std::expected<Rational, Error> c = Rational::fraction(Integer(sign) * a.numerator() * b.denominator(),
                                                                Integer(sign) * a.denominator() * b.numerator());
    return c.has_value() ? std::optional<Rational>(*c) : std::nullopt;
  }
  // The term of f first by degree, then by its indeterminates in order.
  static FormalForm::const_iterator leading(const FormalForm &f) {
    return std::ranges::max_element(f, [](const auto &a, const auto &b) {
      return a.first.size() != b.first.size() ? a.first.size() < b.first.size() : a.first < b.first;
    });
  }
  // q with n = q·d, by dividing leading terms, where that ends with nothing left: ((d + 2)² − 4)/d is d + 4. Each
  // step subtracts a product the expansion itself makes, so n = q·d is an identity of expansions whatever a monomial's
  // powers merge to; none where a leading term does not divide, or past the budget's nodes.
  Traversal<Form> divided(const FormalForm &n, const FormalForm &d) {
    if (d.empty()) {
      co_return std::nullopt;
    }
    const auto top = leading(d);
    FormalForm left = n;
    FormalForm q;
    for (std::size_t steps = 0; !left.empty(); ++steps) {
      const auto term = leading(left);
      if (steps > budget_.value_size || !std::ranges::includes(term->first, top->first)) {
        co_return std::nullopt;
      }
      Key over;
      std::ranges::set_difference(term->first, top->first, std::back_inserter(over));
      const std::optional<Rational> c = ratio(term->second, top->second);
      if (!c.has_value()) {
        co_return std::nullopt;
      }
      const FormalForm one_term{{std::move(over), *c}};
      const Form taken = co_await marble::visit(&Expansion::product, this, one_term, d);
      if (!taken || !accumulate(left, *taken, Rational(-1)) || !accumulate(q, one_term, Rational(1))) {
        co_return std::nullopt;
      }
    }
    co_return q;
  }
  [[nodiscard]] bool decided(XId divisor, Truth zero) const {
    if (asked_ == nullptr) {
      return false;
    }
    const auto found = asked_->find(divisor.value);
    return found != asked_->end() && found->second == zero;
  }
  static FormalFraction nothing() { return FormalFraction{.numerator = {}, .denominator = one(), .plain = false}; }

  // Sums, products, quotients and whole powers as fractions; any other node its expansion over 1.
  Traversal<Fraction> buildFraction(XId c) {
    const ExactExprs::Node &n = x_.node(c);
    if (n.op == XOp::add) {
      // Fractions over one denominator are added first, each denominator's numerators together; a denominator whose
      // numerators cancel is dropped, and one whose numerators are a polynomial times it is that polynomial (1/d −
      // (d + 1)/d is −1; ((d + 2)² − 4)/d is d + 4), before any two denominators are multiplied: m terms that reduce
      // over their own divisors cost m.
      std::map<FormalForm, FormalForm> over; // the numerators, by denominator
      bool plain = true;
      for (const XId a : n.args) {
        const Fraction &f = *(co_await marble::visit(&Expansion::expandFraction, this, a));
        if (!f) {
          co_return std::nullopt;
        }
        plain = plain && f->plain;
        if (!accumulate(over[f->denominator], f->numerator, Rational(1))) {
          co_return std::nullopt;
        }
      }
      FormalFraction out{.numerator = {}, .denominator = one(), .plain = plain};
      if (const auto whole = over.find(one()); whole != over.end()) {
        out.numerator = std::move(whole->second);
        over.erase(whole);
      }
      for (auto group = over.begin(); group != over.end();) {
        Form whole; // the group's fraction where it is a polynomial: 0, a number, or its numerator divided
        if (group->second.empty()) {
          whole = FormalForm{};
        } else if (const std::optional<Rational> number = multiple(group->second, group->first)) {
          whole = FormalForm{{Key{}, *number}};
        } else {
          whole = co_await marble::visit(&Expansion::divided, this, group->second, group->first);
        }
        if (!whole.has_value()) {
          ++group;
          continue;
        }
        if (!accumulate(out.numerator, *whole, Rational(1))) {
          co_return std::nullopt;
        }
        group = over.erase(group);
      }
      for (const auto &[denominator, numerator] : over) { // n/d + n'/d' = (n·d' + n'·d) / (d·d')
        Form above = co_await marble::visit(&Expansion::product, this, out.numerator, denominator);
        if (!above) {
          co_return std::nullopt;
        }
        const Form theirs = co_await marble::visit(&Expansion::product, this, numerator, out.denominator);
        if (!theirs) {
          co_return std::nullopt;
        }
        Form below = co_await marble::visit(&Expansion::product, this, out.denominator, denominator);
        if (!below) {
          co_return std::nullopt;
        }
        if (!accumulate(*above, *theirs, Rational(1))) {
          co_return std::nullopt;
        }
        out.numerator = std::move(*above);
        out.denominator = std::move(*below);
      }
      co_return out;
    }
    if (n.op == XOp::mul) {
      std::vector<const FormalFraction *> factors;
      factors.reserve(n.args.size());
      bool plain = true;
      for (const XId a : n.args) {
        const Fraction &f = *(co_await marble::visit(&Expansion::expandFraction, this, a));
        if (!f) {
          co_return std::nullopt;
        }
        plain = plain && f->plain;
        factors.push_back(&*f);
      }
      if (!plain) { // a factor read as a fraction, or as the 0 a quotient by 0 is: multiplied as fractions
        Fraction out = FormalFraction{.numerator = one(), .denominator = one(), .plain = false};
        for (const FormalFraction *f : factors) {
          out = co_await marble::visit(&Expansion::times, this, *out, *f);
          if (!out) {
            co_return std::nullopt;
          }
        }
        co_return out;
      } // else the product's own expansion, kept by node, is not multiplied out again: below
    }
    if (n.op == XOp::quotient) {
      const XId divisor = n.args[1];
      const std::optional<Rational> number = x_.rational(divisor);
      if (decided(divisor, Truth::yes) || (number && number->is_zero())) {
        co_return nothing(); // a / 0 = 0
      }
      if (number.has_value()) { // by a number: the numerator scaled
        const Fraction &above = *(co_await marble::visit(&Expansion::expandFraction, this, n.args[0]));
        if (!above) {
          co_return std::nullopt;
        }
        const int sign = number->numerator().sign();
        const std::expected<Rational, Error> scale =
            Rational::fraction(Integer(sign) * number->denominator(), Integer(sign) * number->numerator());
        FormalFraction out{.numerator = {}, .denominator = above->denominator, .plain = above->plain};
        if (!scale.has_value() || !accumulate(out.numerator, above->numerator, *scale)) {
          co_return std::nullopt;
        }
        co_return out;
      }
      if (decided(divisor, Truth::no)) {
        const Fraction &below = *(co_await marble::visit(&Expansion::expandFraction, this, divisor));
        if (!below) {
          co_return std::nullopt;
        }
        const Fraction &above = *(co_await marble::visit(&Expansion::expandFraction, this, n.args[0]));
        if (!above) {
          co_return std::nullopt;
        }
        // (n/d) / (n'/d') = (n·d') / (d·n'): n' is the numerator of a value that is not 0
        co_return co_await marble::visit(
            &Expansion::times, this, *above,
            FormalFraction{.numerator = below->denominator, .denominator = below->numerator, .plain = false});
      }
    }
    if (n.op == XOp::pow) {
      const std::optional<Rational> k = x_.rational(n.args[1]);
      // A natural power of a fraction, and its reciprocal (the power −1): of a base decided not 0 the fraction turned
      // over, of one decided 0 the 0 that 0^(−1) is. Another negative power stays an indeterminate, as in the
      // expansion: to invert b^e the base would be multiplied out e times, work that follows the exponent's value.
      const bool inverted = k == Rational(-1);
      if (inverted && decided(n.args[0], Truth::yes)) {
        co_return nothing();
      }
      if (k && k->is_integer() && !x_.rational(n.args[0]) &&
          (inverted ? decided(n.args[0], Truth::no) : k->sign() >= 0)) {
        const std::optional<std::uint64_t> e =
            inverted ? std::optional<std::uint64_t>(1) : k->numerator().as_natural_at_most(budget_.value_size);
        const Fraction &base = *(co_await marble::visit(&Expansion::expandFraction, this, n.args[0]));
        if (!base) {
          co_return std::nullopt;
        }
        if (e && (inverted || !base->plain)) { // a power of a base's own expansion is its expansion's, below
          Form above = co_await marble::visit(&Expansion::power, this, base->numerator, *e);
          if (!above) {
            co_return std::nullopt;
          }
          Form below = co_await marble::visit(&Expansion::power, this, base->denominator, *e);
          if (!below) {
            co_return std::nullopt;
          }
          co_return inverted ? FormalFraction{.numerator = std::move(*below), .denominator = std::move(*above)}
                             : FormalFraction{.numerator = std::move(*above), .denominator = std::move(*below)};
        }
      }
    }
    const Form &whole = *(co_await marble::visit(&Expansion::expand, this, c));
    if (!whole) {
      co_return std::nullopt;
    }
    co_return FormalFraction{.numerator = *whole, .denominator = one(), .plain = true};
  }

  static FormalForm one() { return FormalForm{{Key{}, Rational(1)}}; }
  static FormalForm indeterminate(XId c) { return FormalForm{{Key{c.value}, Rational(1)}}; }

  // into += scale·f, terms that cancel dropped; false past the budget
  bool accumulate(FormalForm &into, const FormalForm &f, const Rational &scale) {
    for (const auto &[key, q] : f) {
      Rational &at = into[key];
      at = at + (scale * q);
      if (at.is_zero()) {
        into.erase(key);
      } else if (at.numerator_bits() > budget_.number_bits || at.denominator_bits() > budget_.number_bits) {
        return false;
      }
    }
    return into.size() <= budget_.value_size;
  }

  // `pairs` products of terms of `limbs`-limb coefficients and `length`-long monomials, charged as the tower charges
  // its pairs; false past the comparison's limit (cut_: the expansions it stops are not kept)
  bool charge(std::uint64_t pairs, std::uint64_t limbs, std::uint64_t length) {
    if (!detail::meter_of(x_.context())
             .spend_ops(detail::pair_ops(pairs, limbs) + (SaturatingCount(pairs) * length), "a formal expansion")
             .has_value()) {
      cut_ = true;
      return false;
    }
    return true;
  }

  // A monomial's roots of rationals as one: √a·√b = g·√(ab/g²), g = gcd(a, b), so that √2·√3 is √6 and √2·√6 is
  // 2·√3; the root made as the arithmetic makes it (√(s²·f) = s·√f). Out of `key`, the factor they leave, whose
  // expansion multiplies the term; none where fewer than two merge.
  std::optional<XId> merged(Key &key) {
    const auto radicand = [&](std::uint32_t id) -> std::optional<Integer> {
      const ExactExprs::Node &n = x_.node(XId{id});
      const std::optional<Rational> r = n.op == XOp::sqrt ? x_.rational(n.args[0]) : std::nullopt;
      return r && r->denominator() == Integer(1) && r->sign() > 0 ? std::optional(r->numerator()) : std::nullopt;
    };
    if (std::ranges::count_if(key, [&](std::uint32_t id) { return radicand(id).has_value(); }) < 2) {
      return std::nullopt;
    }
    Integer value(1);
    Integer outside(1);
    for (auto it = key.begin(); it != key.end();) {
      const std::optional<Integer> r = radicand(*it);
      if (!r) {
        ++it;
        continue;
      }
      const Integer g = gcd(value, *r);
      value = divexact(value, g) * divexact(*r, g);
      outside = outside * g;
      it = key.erase(it);
    }
    return x_.mul(x_.number(Rational(outside)), x_.sqrt(x_.number(Rational(value))));
  }

  // a·b distributed: each pair of monomials merged, a root met in both replaced by its radicand's expansion
  Traversal<Form> product(const FormalForm &a, const FormalForm &b) {
    if (a.size() > budget_.value_size / std::max<std::size_t>(b.size(), 1)) {
      co_return std::nullopt;
    }
    std::uint64_t limbs = 1;
    std::uint64_t length = 0;
    for (const FormalForm *side : {&a, &b}) {
      for (const auto &[key, q] : *side) {
        limbs = std::max(limbs, detail::limbs(std::max(q.numerator_bits(), q.denominator_bits())));
        length = std::max<std::uint64_t>(length, key.size());
      }
    }
    if (!charge(a.size() * b.size(), limbs, 2 * length)) {
      co_return std::nullopt;
    }
    FormalForm out;
    for (const auto &[s, p] : a) {
      for (const auto &[t, q] : b) {
        Key key;
        std::ranges::merge(s, t, std::back_inserter(key));
        if (key.size() > budget_.value_size) {
          co_return std::nullopt; // a monomial past the budget's nodes (a power of an indeterminate)
        }
        // its powers of one base merged (2^(1/3)·2^(2/3) is 2, e^a·e^b is e^(a + b), √w·√w is w), then its square
        // roots of integers: what they make multiplies the term by its expansion
        std::vector<XId> factors;
        factors.reserve(key.size());
        for (const std::uint32_t id : key) {
          factors.push_back(XId{id});
        }
        std::vector<XId> rests = x_.merge_powers_of_one_base(factors, ExactExprs::Repeats::kept);
        if (factors.size() != key.size()) {
          key.clear();
          for (const XId f : factors) {
            key.push_back(f.value);
          }
        }
        if (const std::optional<XId> roots = merged(key)) {
          rests.push_back(*roots);
        }
        Form term = FormalForm{{std::move(key), p * q}};
        for (const XId rest : rests) {
          const Form &f = *(co_await marble::visit(&Expansion::expand, this, rest));
          term = f ? co_await marble::visit(&Expansion::product, this, *term, *f) : std::nullopt;
          if (!term) {
            co_return std::nullopt;
          }
        }
        if (!accumulate(out, *term, Rational(1))) {
          co_return std::nullopt;
        }
      }
    }
    co_return out;
  }

  ExactExprs &x_;
  std::map<std::uint32_t, Form> &memo_;
  const std::unordered_map<std::uint32_t, Truth> *asked_ = nullptr; // the decision's divisors: whether each is 0
  std::map<std::uint32_t, Fraction> *fractions_ = nullptr;          // the decision's fractions, by node
  const Budget &budget_;
  bool cut_ = false;
  inline static const Form none_;
  inline static const Fraction noFraction_;
};

} // namespace

bool ExactExprs::formally_equal(XId a, XId b) {
  // A size is one indeterminate in this proof. Expansion cannot introduce a size
  // operand absent from the other expression.
  if ((node(a).op == XOp::size && !reads(*this, b, a)) || (node(b).op == XOp::size && !reads(*this, a, b))) {
    return false;
  }
  return detail::decided_within(ctx_, [&] {
    Expansion expansion(*this, decider().formal);
    const Form &fa = expansion.form(a);
    if (!fa) {
      return false;
    }
    const Form &fb = expansion.form(b); // the memo's references stay valid as it grows
    return fb && *fa == *fb;
  });
}

std::vector<XId> ExactExprs::formal_divisors(XId c) {
  Decider &d = decider();
  struct At {
    XId value;
    std::size_t depth; // the divisors it is inside
  };
  std::vector<At> found;
  std::vector<At> pending{At{.value = c, .depth = 0}};
  std::unordered_set<std::uint32_t> visited;
  // a divisor met for the first time in this decision is read through, for the divisors inside it; one met before
  // has been, and it and they have their answers
  const auto divisor = [&](XId b, std::size_t depth) {
    if (d.divisors.contains(b.value)) {
      return;
    }
    found.push_back(At{.value = b, .depth = depth + 1});
    pending.push_back(At{.value = b, .depth = depth + 1});
  };
  while (!pending.empty()) {
    const At at = pending.back();
    pending.pop_back();
    if (!visited.insert(at.value.value).second) {
      continue;
    }
    const Node &n = node(at.value);
    if (n.op == XOp::add || n.op == XOp::mul) {
      for (const XId a : n.args) {
        pending.push_back(At{.value = a, .depth = at.depth});
      }
    } else if (n.op == XOp::quotient) {
      pending.push_back(At{.value = n.args[0], .depth = at.depth});
      if (!rational(n.args[1])) {
        divisor(n.args[1], at.depth);
      }
    } else if (n.op == XOp::pow) {
      // a natural power's base is read through; a reciprocal's base is a divisor; another negative power is opaque
      if (const std::optional<Rational> k = rational(n.args[1]); k && k->is_integer() && !rational(n.args[0])) {
        if (*k == Rational(-1)) {
          divisor(n.args[0], at.depth);
        } else if (k->sign() >= 0) {
          pending.push_back(At{.value = n.args[0], .depth = at.depth});
        }
      }
    }
  }
  charge(SaturatingCount(visited.size()));
  // the innermost first: a divisor's own divisors have their answers when it is asked
  marble::sort(found, [](const At &a, const At &b) { return a.depth > b.depth; });
  std::vector<XId> out;
  out.reserve(found.size());
  for (const At &at : found) {
    if (std::ranges::find(out, at.value) == out.end()) {
      out.push_back(at.value);
    }
  }
  return out;
}

bool ExactExprs::formally_zero_as_fraction(XId c) {
  return detail::decided_within(ctx_, [&] {
    Decider &d = decider();
    Expansion expansion(*this, d.formal, d.divisors, d.fractions);
    const Fraction &f = expansion.fraction(c);
    return f.has_value() && !f->plain && f->numerator.empty();
  });
}

} // namespace marble::math
