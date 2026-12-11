// A product state against windows' matrices (ProductState.h).

#include "Certify/ProductState.h"

#include <optional>
#include <vector>

namespace marble::certify {

using math::Rational;
using math::RealBall;
using math::XId;

namespace {

// The precision of the search's balls: the multiplicities' own balls are the decider's first (64 bits).
constexpr long kStateBits = 64;

} // namespace

RealBall productStateExpectation(const std::vector<construct::StateTerm> &terms,
                                 const std::vector<std::optional<RealBall>> &weights, const RealBall &x,
                                 const RealBall &z) {
  const RealBall one = RealBall::of(Rational(1), kStateBits);
  const RealBall cosineSquared = one.add(z, kStateBits).mul_2exp(-1);
  const RealBall sineSquared = one.sub(z, kStateBits).mul_2exp(-1);
  const RealBall cross = x.mul_2exp(-1);
  std::vector<RealBall> cosinePowers = {one};
  std::vector<RealBall> sinePowers = {one};
  RealBall value = RealBall::of(Rational(0), kStateBits);
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const auto &term = terms[i];
    if (!weights[i]) {
      continue; // a term whose multiplicity has no ball is left out of the search
    }
    while (cosinePowers.size() <= term.width) {
      cosinePowers.push_back(cosinePowers.back().mul(cosineSquared, kStateBits));
      sinePowers.push_back(sinePowers.back().mul(sineSquared, kStateBits));
    }
    for (unsigned zeros = 0; zeros <= 2 * term.width; ++zeros) {
      if (term.kappa[zeros].is_zero()) {
        continue;
      }
      RealBall monomial = cosinePowers[zeros / 2].mul(sinePowers[term.width - ((zeros + 1) / 2)], kStateBits);
      if ((zeros & 1U) != 0) {
        monomial = monomial.mul(cross, kStateBits);
      }
      value =
          value.add(weights[i]->mul(RealBall::of(term.kappa[zeros], kStateBits), kStateBits).mul(monomial, kStateBits),
                    kStateBits);
    }
  }
  return value;
}

std::optional<ProductState> productState(math::ExactExprs &x, const std::vector<construct::StateTerm> &terms,
                                         const std::function<std::optional<RealBall>(XId)> &measure,
                                         unsigned gridBits) {
  std::vector<std::optional<RealBall>> weights;
  for (const construct::StateTerm &t : terms) {
    weights.push_back(measure(t.multiplicity));
    if (t.width == 0 || t.kappa.size() != 2 * t.width + 1) {
      return std::nullopt;
    }
  }
  const auto span = static_cast<std::int64_t>(std::uint64_t{1} << gridBits);
  const RealBall one = RealBall::of(Rational(1), kStateBits);
  // the best state so far, replaced only by one whose modulus is certainly greater: of states the balls do not order,
  // the first is kept
  RealBall best = RealBall::of(Rational(0), kStateBits);
  std::int64_t at = 0;
  int sign = 1;
  for (std::int64_t a = -span; a <= span; ++a) {
    const RealBall xv = RealBall::of(*Rational::fraction(math::Integer(a), math::power2(gridBits)), kStateBits);
    const RealBall zv = *one.sub(xv.mul(xv, kStateBits), kStateBits).sqrt(kStateBits); // 1 − x² ≥ 0
    for (const int side : {1, -1}) {
      const RealBall value = productStateExpectation(terms, weights, xv, side > 0 ? zv : zv.neg());
      const RealBall modulus = value.abs();
      if (modulus.above(best)) {
        best = modulus;
        at = a;
        sign = side;
      }
    }
  }
  if (!best.above(RealBall::of(Rational(0), kStateBits))) {
    return std::nullopt;
  }
  // the exact value at x = at/2^gridBits, z = sign·√(1 − x²): Σ m_i·(p_i + q_i·z), each a number of
  // Q[z]/(z² − (1 − x²)), the powers of (1 ± z)/2 multiplied out
  const Rational xr = *Rational::fraction(math::Integer(at), math::power2(gridBits));
  const Rational zz = Rational(1) - xr * xr; // z²
  const Rational half = *Rational::fraction(math::Integer(1), math::Integer(2));
  struct Quadratic {
    Rational p;
    Rational q; // the coefficient of z
  };
  const auto times = [&](const Quadratic &a, const Quadratic &b) {
    return Quadratic{.p = a.p * b.p + a.q * b.q * zz, .q = a.p * b.q + a.q * b.p};
  };
  const Quadratic c2{.p = half, .q = half};  // (1 + z)/2
  const Quadratic s2{.p = half, .q = -half}; // (1 − z)/2
  std::vector<XId> constant;
  std::vector<XId> linear;
  for (const construct::StateTerm &t : terms) {
    Quadratic sum{.p = Rational(0), .q = Rational(0)};
    for (unsigned zeros = 0; zeros <= 2 * t.width; ++zeros) {
      if (t.kappa[zeros].is_zero()) {
        continue;
      }
      const unsigned b = 2 * t.width - zeros;
      Quadratic term{.p = t.kappa[zeros] * ((zeros & 1U) != 0 ? xr * half : Rational(1)), .q = Rational(0)};
      for (unsigned i = 0; i < zeros / 2; ++i) {
        term = times(term, c2);
      }
      for (unsigned i = 0; i < b / 2; ++i) {
        term = times(term, s2);
      }
      sum.p += term.p;
      sum.q += term.q;
    }
    constant.push_back(x.mul(t.multiplicity, x.number(sum.p)));
    linear.push_back(x.mul(t.multiplicity, x.number(sum.q)));
  }
  const XId root = x.sqrt(x.number(zz));
  const XId zv = sign > 0 ? root : x.neg(root);
  const XId value = x.abs(x.add(x.add(constant), x.mul(x.add(linear), zv)));
  return ProductState{.value = value,
                      .rule =
                          "the product state with Bloch vector (" + x.text(x.number(xr)) + ", 0, " + x.text(zv) + ")"};
}

} // namespace marble::certify
