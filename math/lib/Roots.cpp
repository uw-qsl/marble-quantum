// Step 5 of the decider: the sign of a univariate integer polynomial at every integer x >= 0, decided exactly on
// FLINT's integer polynomials.
//
// Only the signs at integers matter, so the search never separates roots closer together than the integers and needs
// no squarefree part. It walks the interval that can hold a root (see find_negative) left to right through dyadic
// intervals with integer ends, and returns the first integer where e < 0:
// - each interval first has e evaluated at its leftmost integers, as many as the degree: about the cost of one
//   Descartes test, exact, and enough to settle an interval that narrow;
// - a wider one then gets a Descartes bound on the roots inside it (Collins-Akritas, with the bisection's polynomials
//   scaled to (0, 1)): with none, e has one sign on it, which the evaluations showed; otherwise it is halved.

#include "Roots.h"

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

#include "Store.h"
#include "marble/math/Faults.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {
namespace {

// The prices of step 5's arithmetic on q (Cost.h), charged before the work; false once the total passes the budget: an
// evaluation at x (evaluation_steps) and a Taylor shift by k (taylor_shift_steps). Both scale with the size of x or k,
// so a large point or shift is never charged as a small one.
std::pair<std::uint64_t, std::uint64_t> size_of(const IntPoly &q) { // the number of coefficients, and their max bits
  return {static_cast<std::uint64_t>(q.degree()) + 1,
          static_cast<std::uint64_t>(std::abs(fmpz_poly_max_bits(q.get())))};
}
bool charge_evaluation(Meter &meter, const IntPoly &q, const Integer &x) {
  const auto [n, bits] = size_of(q);
  return meter.spend(evaluation_steps(n, bits, x.bits()), "step 5's search").has_value();
}
bool charge_shift(Meter &meter, const IntPoly &q, const Integer &k) {
  const auto [n, bits] = size_of(q);
  return meter.spend(taylor_shift_steps(n, bits, k.bits()), "step 5's search").has_value();
}

// The number of sign changes of the coefficients of (x + 1)^n Q(1 / (x + 1)): a bound on the number of roots of Q in
// (0, 1), with multiplicity, and 0 exactly when there is none.
slong descartes(const IntPoly &q) {
  IntPoly t;
  fmpz_poly_reverse(t.get(), q.get(), q.degree() + 1);
  fmpz_poly_taylor_shift(t.get(), t.get(), Integer(1).raw());
  slong changes = 0;
  int last = 0;
  for (slong i = 0; i < fmpz_poly_length(t.get()); ++i) {
    const int s = fmpz_sgn(fmpz_poly_get_coeff_ptr(t.get(), i));
    if (s != 0) {
      changes += last != 0 && s != last ? 1 : 0;
      last = s;
    }
  }
  return changes;
}

// Every positive root of f is below 2^m, by Kioustelidis' bound 2 * max |a_{n-i} / a_n|^(1/i) over the coefficients
// of sign opposite to a_n, with |a_{n-i} / a_n| < 2^(bits(a_{n-i}) - bits(a_n) + 1). (Cauchy's bound 1 + max
// |a_i / a_n| is exponentially worse when the coefficients are large and the roots are not: 2^384 for
// (x - 1000)^64 - 1, where this gives 2^17.) nullopt when no coefficient changes sign: f has no positive root.
std::optional<slong> root_bound(const IntPoly &f) {
  const slong n = f.degree();
  const fmpz *lead = fmpz_poly_get_coeff_ptr(f.get(), n);
  const auto lead_bits = static_cast<slong>(fmpz_bits(lead));
  std::optional<slong> exponent;
  for (slong i = 1; i <= n; ++i) {
    const fmpz *a = fmpz_poly_get_coeff_ptr(f.get(), n - i);
    if (fmpz_sgn(a) == 0 || fmpz_sgn(a) == fmpz_sgn(lead)) {
      continue;
    }
    const slong numerator = static_cast<slong>(fmpz_bits(a)) - lead_bits + 1;
    exponent = std::max(exponent.value_or(0), numerator > 0 ? (numerator + i - 1) / i : 0);
  }
  if (!exponent.has_value()) {
    return std::nullopt;
  }
  return 1 + *exponent;
}

int sign_at(const IntPoly &f, const Rational &x) {
  Rational value;
  fmpz_poly_evaluate_fmpq(value.raw(), f.get(), x.raw());
  return value.sign();
}

int sign_at(const IntPoly &f, const Integer &x) {
  Integer value;
  fmpz_poly_evaluate_horner_fmpz(value.raw(), f.get(), x.raw()); // Horner's rule, as charge_evaluation prices it
  return value.sign();
}

// What find_negative learned: the smallest integer x >= 0 with f(x) < 0, if there is one; `refused` when the search
// went over its budget, and then nothing is known.
struct NegativeSearch {
  bool refused = false;
  std::optional<Integer> witness;
};

// Walks the integers upward, evaluating each at most once, so overlapping intervals never pay for an integer twice.
class Walk {
public:
  Walk(const IntPoly *f, Meter *meter) : f_(*f), meter_(*meter) {}

  // Evaluates f at every integer from the next one up to `last`, and returns the first negative one, if any.
  NegativeSearch up_to(const Integer &last) {
    for (; next_ <= last; next_ += Integer(1)) {
      if (!charge_evaluation(meter_, f_, next_)) {
        return NegativeSearch{.refused = true};
      }
      // The injected fault root_neighbors reads an integer's sign from the half-integer before it instead.
      const int sign = fault_on(Fault::root_neighbors)
                           ? sign_at(f_, Rational(next_) - *Rational::fraction(Integer(1), Integer(2)))
                           : sign_at(f_, next_);
      if (sign < 0) {
        return NegativeSearch{.witness = next_};
      }
    }
    return {};
  }
  // Every integer below `x` is known to have f >= 0.
  void skip_to(const Integer &x) { next_ = std::max(next_, x); }

private:
  const IntPoly &f_;
  Meter &meter_;
  Integer next_ = Integer(0);
};

// The least integer in (above, below] where f < 0, given f(above) >= 0 > f(below) and one simple root between them:
// Newton's iteration from `below`, whose correct bits double, bisecting after a step that leaves the bracket or does
// not halve it, so at most twice the bits of the bracket in evaluations (safeguarded Newton, as Numerical Recipes'
// rtsafe). This avoids a Descartes test per bisection level, each a Taylor shift of the whole polynomial.
NegativeSearch crossing(const IntPoly &f, Integer above, Integer below, Meter &meter) {
  IntPoly slope;
  fmpz_poly_derivative(slope.get(), f.get());
  const auto value_at = [&](const IntPoly &q, const Integer &x) -> std::optional<Integer> {
    if (!charge_evaluation(meter, q, x)) {
      return std::nullopt;
    }
    Integer value;
    fmpz_poly_evaluate_horner_fmpz(value.raw(), q.get(), x.raw());
    return value;
  };
  bool halved = true;
  while (below - above > Integer(1)) {
    const Integer width = below - above;
    Integer next;
    fmpz_fdiv_q_2exp(next.raw(), (above + below).raw(), 1);
    if (halved) {
      const std::optional<Integer> value = value_at(f, below);
      const std::optional<Integer> gradient = value_at(slope, below);
      if (!value.has_value() || !gradient.has_value()) {
        return NegativeSearch{.refused = true};
      }
      if (!gradient->is_zero()) {
        Integer step;
        fmpz_fdiv_q(step.raw(), value->raw(), gradient->raw());
        const Integer newton = std::min(below - step, below - Integer(1)); // move at least 1, so the bracket shrinks
        if (newton > above) {
          next = newton;
        }
      }
    }
    const std::optional<Integer> at = value_at(f, next);
    if (!at.has_value()) {
      return NegativeSearch{.refused = true};
    }
    (at->sign() < 0 ? below : above) = next;
    halved = (below - above) * Integer(2) <= width;
  }
  return NegativeSearch{.witness = below};
}

// The smallest integer x >= 0 with f(x) < 0. The search runs in coordinates centered on the roots' centroid c (their
// mean, -a_{n-1} / (n a_n), rounded): g(y) = f(c + y). There the root bounds of g(y) and g(-y) measure how far the
// roots spread, not where they are, so the interval that can hold a root, (c - 2^ml, c + 2^mr), is as narrow as the
// roots allow, and f has one sign on each side of it. (Centered at 0, (x - 1000)^2048 + 1 gets the bound 2^22 and
// coefficients scaled by 2^(22 * 2048) in the bisection; centered, it is y^2048 + 1, with no real root.)
NegativeSearch find_negative(const IntPoly &f, Meter &meter) {
  if (fmpz_poly_is_zero(f.get()) != 0) {
    return {};
  }
  Walk walk(&f, &meter);
  const slong n = f.degree();
  if (n <= 0) {
    return walk.up_to(Integer(0));
  }
  Integer c; // round(-a_{n-1} / (n a_n)) = floor((2 num + den) / (2 den)), if positive
  {
    Integer numerator;
    fmpz_neg(numerator.raw(), fmpz_poly_get_coeff_ptr(f.get(), n - 1));
    Integer denominator;
    fmpz_mul_si(denominator.raw(), fmpz_poly_get_coeff_ptr(f.get(), n), n);
    fmpz_fdiv_q(c.raw(), (numerator * Integer(2) + denominator).raw(), (denominator * Integer(2)).raw());
    c = std::max(c, Integer(0));
  }
  IntPoly g = f;
  if (c.sign() > 0) {
    if (!charge_shift(meter, f, c)) {
      return NegativeSearch{.refused = true};
    }
    fmpz_poly_taylor_shift(g.get(), f.get(), c.raw());
  }
  IntPoly mirrored = g; // g(-y)
  for (slong i = 1; i <= n; i += 2) {
    fmpz_neg(fmpz_poly_get_coeff_ptr(mirrored.get(), i), fmpz_poly_get_coeff_ptr(mirrored.get(), i));
  }
  const auto power = [](slong k) { // 2^k, about the size of f's coefficients; the meter prices the work using it
    Integer out;
    fmpz_one_2exp(out.raw(), static_cast<ulong>(k));
    return out;
  };
  const std::optional<slong> right = root_bound(g);
  const std::optional<slong> left = root_bound(mirrored);
  Integer low = left.has_value() ? c - power(*left) : c; // every real root of f is in (low, high), or is c itself
  const Integer high = right.has_value() ? c + power(*right) : c;
  if (low.sign() > 0) { // one sign on [0, low], which f(0) shows
    if (const NegativeSearch found = walk.up_to(Integer(0)); found.refused || found.witness.has_value()) {
      return found;
    }
    walk.skip_to(low);
  } else {
    low = Integer(0);
  }
  // [low, low + 2^m] covers [low, high]; its polynomial on (0, 1) is q0(t) = f(low + 2^m t) = g(low - c + 2^m t).
  const slong m = std::max<slong>(1, static_cast<slong>((high - low).bits()));
  IntPoly q0;
  const Integer offset = low - c;
  if (!charge_shift(meter, g, offset)) {
    return NegativeSearch{.refused = true};
  }
  fmpz_poly_taylor_shift(q0.get(), g.get(), offset.raw());
  for (slong i = 1; i <= n; ++i) {
    fmpz_mul_2exp(fmpz_poly_get_coeff_ptr(q0.get(), i), fmpz_poly_get_coeff_ptr(q0.get(), i),
                  static_cast<ulong>(m * i));
  }
  const Integer leaf(std::max<slong>(n, 1)); // evaluating this many integers costs about one Descartes test
  struct Node {
    IntPoly q;
    Integer c; // [low + c * 2^(m - k), low + (c + 1) * 2^(m - k)]
    slong k = 0;
  };
  std::vector<Node> stack;
  stack.push_back(Node{.q = std::move(q0), .c = Integer(0), .k = 0});
  while (!stack.empty()) {
    const Node node = std::move(stack.back());
    stack.pop_back();
    const Integer width = power(m - node.k);
    const Integer start = low + node.c * width;
    if (const NegativeSearch found = walk.up_to(start + std::min(width, leaf));
        found.refused || found.witness.has_value()) {
      return found;
    }
    if (width <= leaf) {
      continue;
    }
    if (!charge_shift(meter, node.q, Integer(1))) {
      return NegativeSearch{.refused = true};
    }
    const slong changes = descartes(node.q);
    if (changes == 0) { // one sign on (start, start + width), which f(start + 1) showed
      walk.skip_to(start + width);
      continue;
    }
    if (changes == 1) { // one simple root, so the sign changes once; a root exactly at the end is left to the halves
      const Integer end = start + width;
      if (!charge_evaluation(meter, f, end)) {
        return NegativeSearch{.refused = true};
      }
      const int last = sign_at(f, end);
      if (last < 0) { // the walk showed f >= 0 up to start + leaf
        return crossing(f, start + leaf, end, meter);
      }
      if (last > 0) { // negative only left of the root, where the walk found no integer
        walk.skip_to(end);
        continue;
      }
    }
    if (!charge_shift(meter, node.q, Integer(1))) {
      return NegativeSearch{.refused = true};
    }
    IntPoly left_half = node.q; // 2^n q(x / 2), on the left half
    for (slong i = 0; i < n; ++i) {
      fmpz_mul_2exp(fmpz_poly_get_coeff_ptr(left_half.get(), i), fmpz_poly_get_coeff_ptr(left_half.get(), i),
                    static_cast<ulong>(n - i));
    }
    IntPoly right_half; // left_half(x + 1), on the right half
    fmpz_poly_taylor_shift(right_half.get(), left_half.get(), Integer(1).raw());
    const Integer two_c = node.c * Integer(2);
    stack.push_back(Node{.q = std::move(right_half), .c = two_c + Integer(1), .k = node.k + 1});
    stack.push_back(Node{.q = std::move(left_half), .c = two_c, .k = node.k + 1});
  }
  // Past low + 2^m >= high, f has one sign, which f there showed.
  return walk.up_to(low + power(m));
}

} // namespace

std::optional<UnivariateAnswer> univariate_sign(IntPoly f, Meter &meter) {
  const NegativeSearch negative = find_negative(f, meter);
  if (negative.refused) {
    return std::nullopt;
  }
  if (!negative.witness.has_value()) {
    return UnivariateAnswer{.sign = UnivariateSign::nonneg};
  }
  UnivariateAnswer mixed{.sign = UnivariateSign::mixed, .witness = negative.witness};
  if (negative.witness->sign() > 0) {
    return mixed; // e(0) >= 0: the search passed it
  }
  IntPoly g; // -e - 1 >= 0 exactly where e < 0, at integers: e is neg exactly when g has no negative integer
  fmpz_poly_neg(g.get(), f.get());
  fmpz_poly_sub_si(g.get(), g.get(), 1);
  const NegativeSearch nonneg = find_negative(g, meter);
  if (nonneg.refused) {
    return std::nullopt;
  }
  return nonneg.witness.has_value() ? mixed : UnivariateAnswer{.sign = UnivariateSign::neg};
}

} // namespace marble::math::detail
