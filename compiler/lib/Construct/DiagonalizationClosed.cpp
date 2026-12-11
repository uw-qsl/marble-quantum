// The diagonalization's α in closed form (Diagonalization.h): Σ_k |ε(k)| over the L² momenta of a torus of side L =
// 2^b, as an exact expression of O(1) nodes whatever L, for the stencils whose zero set ε = 0 is a union of lines. The
// sum is never taken term by term there.
//
// ε(k) = Σ_c H_c·cos(θ·d_c), θ = 2π(a, c)/L, one class c per pair ±d (H_c the sum of both's coefficients h).
// Three facts:
//  * a change of the pair (a, c) by a matrix of odd determinant is a bijection of Z_L² (L a power of 2), so a stencil
//    of two classes whose offsets' determinant is odd is the stencil of the axes; offsets with a common factor
//    g = 2^s·o: the odd o is a bijection of Z_L, the 2^s folds the torus onto L' = L / 2^s, each point 4^s times
//    (θ·d then runs over Z_L' alone);
//  * |cos(2πu/M)| summed over u ∈ Z_M, M ≥ 4 a power of 2, is A(M) = 2·cot(π/M): the points are spaced by π/N, N = M/2,
//    over two periods of |cos|, and Σ_{j<N}|cos(jπ/N)| = cot(π/2N) for N even (Σ|cos((2j+1)π/2N)| = csc(π/2N));
//  * cos u + cos v = 2·cos((u+v)/2)·cos((u−v)/2), and the coefficients' signs move by u → u + M/2, so only |H| counts.
// The three stencils: one class (an axis): Σ|ε| = 4^s·|H|·M·A(M); two classes of equal |H| whose offsets'
// determinant is odd (the nearest neighbours): 4^s·|H|·4·(2·csc²(π/M) − 1), the sum Σ|cos u + cos v| = 4(E² + O²) with
// E = cot(π/M), O = csc(π/M) the sums over the even and the odd points of the sum's diagonals; two classes of equal |H|
// whose determinant is 2·(odd) with d₁ ± d₂ even (the diagonals): ε = 2H·cos·cos in the halves e = (d₁ ± d₂)/2, whose
// determinant is odd, a bijection: 4^s·2·|H|·A(M)². M = 2^(b − s) ≥ 4 is required; anything else (a constant term,
// three classes, unequal coefficients, a general dispersion, a side too small for the formulas) is the per-size sum's
// (DiagonalizationTarget.cpp).

#include <algorithm>
#include <bit>
#include <numeric>

#include "Construct/Diagonalization.h"

namespace marble::construct {

using math::XId;

namespace {

struct Class {
  std::int64_t dx = 0;
  std::int64_t dy = 0;
  std::vector<XId> coefficients;
};

} // namespace

std::optional<XId> closedSum(math::ExactExprs &x, const FourierStencil &plan, const math::Integer &sideBits) {
  const auto n = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  std::vector<Class> classes;
  for (const DiagonalizationTerm &t : plan.terms) {
    if (t.dx == 0 && t.dy == 0) {
      return std::nullopt; // a constant term: ε + c has no line for its zero set
    }
    const bool flip = t.dx < 0 || (t.dx == 0 && t.dy < 0); // the representative of ±d
    const std::int64_t dx = flip ? -t.dx : t.dx;
    const std::int64_t dy = flip ? -t.dy : t.dy;
    const auto at = std::ranges::find_if(classes, [&](const Class &c) { return c.dx == dx && c.dy == dy; });
    if (at == classes.end()) {
      classes.push_back(Class{.dx = dx, .dy = dy, .coefficients = {t.h}});
    } else {
      at->coefficients.push_back(t.h);
    }
  }
  std::vector<std::pair<Class, XId>> live; // each class with its coefficient H
  for (Class &c : classes) {
    const XId h = x.add(c.coefficients);
    if (x.is_zero(h) != math::Truth::yes) {
      live.emplace_back(std::move(c), h);
    }
  }
  if (live.empty() || live.size() > 2) {
    return std::nullopt;
  }
  std::int64_t g = 0;
  for (const auto &[c, h] : live) {
    g = std::gcd(g, std::gcd(c.dx, c.dy));
  }
  const auto s = static_cast<std::uint64_t>(std::countr_zero(static_cast<std::uint64_t>(g)));
  const math::Integer mBits = sideBits - math::Integer(static_cast<std::int64_t>(s));
  if (mBits < math::Integer(2)) {
    return std::nullopt; // M = 2^(b − s) < 4
  }
  // M = 2^(b − s) and π/M, their powers open past the decider's enclosures (b of any size: L = 2^(2^32))
  const XId M = x.pow_open(n(2), x.number(math::Rational(mBits)));
  const XId angle = x.mul(x.pow_open(n(2), x.number(math::Rational(math::Integer(0) - mBits))), x.pi()); // π/M
  const XId sine = x.sin(angle);
  const XId cosine = x.cos(angle);
  const XId cot = x.quotient(cosine, sine);
  const XId cscSquared = x.quotient(n(1), x.mul(sine, sine));
  const XId A = x.mul(n(2), cot);
  const XId fold = x.number(math::Rational(math::power2(2 * s))); // 4^s
  const XId h0 = x.abs(live[0].second);
  if (live.size() == 1) {
    return x.mul(std::vector<XId>{fold, h0, M, A});
  }
  if (x.is_zero(x.sub(h0, x.abs(live[1].second))) != math::Truth::yes) {
    return std::nullopt; // unequal coefficients: the zero set is a curve
  }
  const auto d1x = static_cast<__int128>(live[0].first.dx / g);
  const auto d1y = static_cast<__int128>(live[0].first.dy / g);
  const auto d2x = static_cast<__int128>(live[1].first.dx / g);
  const auto d2y = static_cast<__int128>(live[1].first.dy / g);
  const __int128 det = (d1x * d2y) - (d2x * d1y); // offsets are below 2^63: the products fit
  // An odd determinant is a unit mod M = 2^m: (a, c) → (θ·d₁, θ·d₂) is a bijection of Z_M², the nearest neighbours' sum
  if (det % 2 != 0) {
    return x.mul(std::vector<XId>{fold, h0, n(4), x.sub(x.mul(n(2), cscSquared), n(1))});
  }
  // A determinant 2·(odd) with d₁ ± d₂ even (the same parity in both coordinates): ε = 2H·cos·cos in the halves
  // e = (d₁ ± d₂)/2, whose determinant det/2 is odd, a bijection again: the diagonals'
  const bool even = ((d1x - d2x) % 2 == 0) && ((d1y - d2y) % 2 == 0); // the same parity in each coordinate
  if (det % 4 != 0 && even) {
    return x.mul(std::vector<XId>{fold, h0, n(2), A, A});
  }
  return std::nullopt;
}

std::optional<XId> closedAt(math::ExactExprs &x, const FourierStencil &plan, XId side) {
  const std::optional<std::optional<math::Integer>> b = x.two_power(side); // L = 2^b, read by its exponent
  return b && *b ? closedSum(x, plan, **b) : std::nullopt;
}

} // namespace marble::construct
