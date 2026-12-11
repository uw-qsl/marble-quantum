// The rotations of the symbol route (Circulant.h): layer stripping of the pair (P, Q), |P|² + |Q|² = 1 on the circle,
// with real coefficients. Each layer is a rotation Ry of one qubit whose angle, read from the pair's constant terms,
// lowers the pair's degree by one. symbol_route joins the supremum, the factor and the rotations.

#include <algorithm>

#include "CirculantInternal.h"
#include "Cost.h"

namespace marble::math {

namespace circulant {

namespace {

// β = atan2(y, x) modulo 2π, a representative, for ν = √(x² + y²) > 0: 2·arctan(y/(ν + x)) where x is not negative,
// π − 2·arctan(y/(ν − x)) where it is. Each divisor is proved positive; nullopt where it is not.
std::optional<XId> atan2_mod(ExactExprs &x, XId y, XId abscissa, XId nu) {
  const XId zero = x.number(Rational(0));
  if (x.less(abscissa, zero) == Truth::yes) {
    const XId divisor = x.sub(nu, abscissa);
    if (x.less(zero, divisor) != Truth::yes) {
      return std::nullopt;
    }
    return x.sub(x.pi(), x.mul(x.number(Rational(2)), x.atan(x.quotient(y, divisor))));
  }
  const XId divisor = x.add(nu, abscissa);
  if (x.less(zero, divisor) != Truth::yes) {
    return std::nullopt;
  }
  return x.mul(x.number(Rational(2)), x.atan(x.quotient(y, divisor)));
}

// If P is palindromic of degree four, the odd layers have equal angles modulo 2π. Write c_j
// and s_j for the cosine and sine of half of layer j's angle. Equality of the extreme
// coefficients gives c_4 c_0 + s_4 s_0 = 0, since c_1 c_2 c_3 is nonzero. With this factor
// zero, the difference of coefficients 1 and 3 is ±c_2 sin((angle_1 − angle_3)/2).
// At z = ±1, the signal operators give the ordinary and alternating sums of the angles.
// When P vanishes at one end and has magnitude one at the other, the two sums differ by
// an odd π modulo 2π. Their difference is twice the sum of the odd layers, hence each of
// those angles is an odd multiple of π/4.
void prove_odd_quarters(ExactExprs &x, const Prepared &p, XId alpha, std::vector<XId> &angles) {
  if (p.span != 4 || p.symmetry != 1) {
    return;
  }
  const auto norm = x.rational(alpha);
  if (!norm) {
    return;
  }
  Integer plus;
  Integer minus;
  fmpz_poly_evaluate_fmpz(plus.raw(), p.c.get(), Integer(1).raw());
  fmpz_poly_evaluate_fmpz(minus.raw(), p.c.get(), Integer(-1).raw());
  const Rational peak = *norm * Rational(p.scale);
  if (!(plus.is_zero() && Rational(abs(minus)) == peak) && !(minus.is_zero() && Rational(abs(plus)) == peak)) {
    return;
  }
  const XId half_pi = x.mul(x.number(*Rational::fraction(Integer(1), Integer(2))), x.pi());
  for (const std::size_t layer : {1U, 3U}) {
    // The proof fixes the class, and the certified floor locates its unique representative.
    if (const auto half_turns = x.floor_of(x.quotient(angles[layer], half_pi))) {
      const auto multiple = *Rational::fraction(Integer(2) * *half_turns + Integer(1), Integer(4));
      angles[layer] = x.mul(x.number(multiple), x.pi());
    }
  }
}

} // namespace

std::expected<std::optional<std::vector<XId>>, Error> rotations(ExactExprs &x, const Prepared &p, XId alpha,
                                                                const std::vector<XId> &t) {
  using Out = std::optional<std::vector<XId>>;
  const std::uint64_t span = p.span;
  const XId zero = x.number(Rational(0));
  std::vector<XId> P(span + 1);
  std::vector<XId> Q(span + 1);
  for (std::uint64_t j = 0; j <= span; ++j) {
    Integer c;
    fmpz_set(c.raw(), fmpz_poly_get_coeff_ptr(p.c.get(), static_cast<slong>(j)));
    P[j] = x.quotient(x.number(*Rational::fraction(c, p.scale)), alpha);
  }
  // κ² = −p₀·p_L / T(0), positive: z^L·(1 − |P|²) = κ²·T(z)·z^L·T(1/z), compared at z = 0
  const XId kappa2 = x.quotient(x.neg(x.mul(P[0], P[span])), t[0]);
  if (x.less(zero, kappa2) != Truth::yes) {
    return Out();
  }
  const XId kappa = x.sqrt(kappa2);
  for (std::uint64_t j = 0; j <= span; ++j) {
    Q[j] = x.mul(kappa, t[j]);
  }
  std::vector<XId> angles(span + 1);
  const XId two = x.number(Rational(2));
  for (std::uint64_t k = span; k >= 1; --k) {
    // the layer's 12k nodes, each interned at the price of a term of a sum (Cost.h)
    MARBLE_RETURN_IF_ERROR(spend(x, SaturatingCount(12 * k) * detail::kSumTermOps, "a layer of the signal processing"));
    // An antisymmetric stencil of even span has U(z)² = −z^L·I, so the middle layer's pair has p₀ = 0 or q₀ = 0. Below
    // the top layer q₀ is the previous layer's ν, which is positive, so p₀ is exactly 0 and the layer's rotation is 0.
    if (p.symmetry < 0 && span % 2 == 0 && k == span / 2) {
      if (x.less(zero, Q[0]) != Truth::yes) {
        return Out();
      }
      P[0] = zero;
    }
    const XId p0 = P[0];
    const XId q0 = Q[0];
    const bool pZero = x.rational(p0) == Rational(0);
    const XId nu2 = x.add(x.mul(p0, p0), x.mul(q0, q0));
    if (x.less(zero, nu2) != Truth::yes) {
      return Out();
    }
    const XId nu = pZero ? x.abs(q0) : x.sqrt(nu2);
    const std::optional<XId> beta = atan2_mod(x, p0, q0, nu);
    if (!beta) {
      return Out();
    }
    angles[k] = x.mul(x.number(Rational(-2)), *beta);
    std::vector<XId> nextP(k);
    std::vector<XId> nextQ(k);
    for (std::uint64_t j = 0; j < k; ++j) {
      nextP[j] = x.quotient(x.sub(x.mul(q0, P[j + 1]), x.mul(p0, Q[j + 1])), nu);
      // (p₀² + q₀²)/ν = ν exactly at j = 0: the next layer's q₀ is a node already
      nextQ[j] = j == 0 ? nu : x.quotient(x.add(x.mul(p0, P[j]), x.mul(q0, Q[j])), nu);
    }
    P = std::move(nextP);
    Q = std::move(nextQ);
  }
  // The constant pair left after stripping is a unit vector, and G₀ takes |0⟩ to it.
  const std::optional<XId> gamma = atan2_mod(x, Q[0], P[0], x.number(Rational(1)));
  if (!gamma) {
    return Out();
  }
  angles[0] = x.mul(two, *gamma);
  prove_odd_quarters(x, p, alpha, angles);
  return Out(std::move(angles));
}

} // namespace circulant

namespace {

// The route itself, uncached (symbol_route keeps its results).
std::expected<std::optional<SymbolRoute>, Error> routeOf(ExactExprs &x, const Stencil &stencil) {
  using Out = std::optional<SymbolRoute>;
  std::optional<circulant::Prepared> p;
  MARBLE_ASSIGN_OR_RETURN(p, circulant::prepare(x, stencil));
  if (!p || p->span == 0) {
    return Out();
  }
  MARBLE_TRY(top, circulant::peak(x, *p));
  const SymbolSupremum supremum = circulant::supremum_of(x, *p, top);
  MARBLE_TRY(factor, circulant::inside_factor(x, *p, top));
  if (!factor) {
    return Out();
  }
  std::optional<std::vector<XId>> angles;
  MARBLE_ASSIGN_OR_RETURN(angles, circulant::rotations(x, *p, supremum.alpha, *factor));
  if (!angles) {
    return Out();
  }
  // An angle the output file cannot write (a ball that holds 0 and no proof that it is 0) declines the route here,
  // not at lowering.
  if (!std::ranges::all_of(*angles, [&](XId a) { return x.nearest(a).has_value(); })) {
    return Out();
  }
  return Out(SymbolRoute{.supremum = supremum, .shift = p->shift, .rotations = std::move(*angles)});
}

} // namespace

std::expected<std::optional<SymbolRoute>, Error> symbol_route(ExactExprs &x, const Stencil &stencil) {
  using Out = std::optional<SymbolRoute>;
  SaturatingCount keyOps(stencil.terms.size());
  for (const auto &[offset, coefficient] : stencil.terms) {
    keyOps = keyOps + detail::built_ops(coefficient);
  }
  MARBLE_RETURN_IF_ERROR(circulant::spend(x, keyOps, "reading a stencil route's key"));
  // Every sum node of a compilation that reads the same stencil asks the same question, and a route costs the roots of
  // a polynomial of degree 2L·e, so routes are kept in the table's slot. A refusal is not kept: it is the scope's.
  using Routes = std::map<decltype(stencil.terms), Out>;
  std::shared_ptr<void> &slot = x.algebraic().routes;
  if (slot == nullptr) {
    slot = std::make_shared<Routes>();
  }
  Routes &kept = *std::static_pointer_cast<Routes>(slot);
  if (const auto found = kept.find(stencil.terms); found != kept.end()) {
    return found->second;
  }
  std::expected<Out, Error> made = routeOf(x, stencil);
  if (made.has_value()) {
    kept.emplace(stencil.terms, *made);
  }
  return made;
}

} // namespace marble::math
