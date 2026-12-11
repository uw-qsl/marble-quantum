// The Fejér–Riesz factor of the symbol route (Circulant.h): the chosen roots (CirculantRoots.cpp) multiplied out as the
// polynomial T from real factors only, a conjugate pair as one real quadratic, so every coefficient of T is real.

#include <algorithm>

#include "CirculantInternal.h"

namespace marble::math::circulant {

namespace {

using Poly = std::vector<XId>;

// t·(z − r), and t·(z² − s·z + n)
Poly times_linear(ExactExprs &x, const Poly &t, XId r) {
  Poly out(t.size() + 1, x.number(Rational(0)));
  for (std::size_t k = 0; k < t.size(); ++k) {
    out[k + 1] = x.add(out[k + 1], t[k]);
    out[k] = x.sub(out[k], x.mul(r, t[k]));
  }
  return out;
}

Poly times_quadratic(ExactExprs &x, const Poly &t, XId s, XId n) {
  Poly out(t.size() + 2, x.number(Rational(0)));
  for (std::size_t k = 0; k < t.size(); ++k) {
    out[k + 2] = x.add(out[k + 2], t[k]);
    out[k + 1] = x.sub(out[k + 1], x.mul(s, t[k]));
    out[k] = x.add(out[k], x.mul(n, t[k]));
  }
  return out;
}

} // namespace

std::expected<std::optional<std::vector<XId>>, Error> inside_factor(ExactExprs &x, const Prepared &p,
                                                                    const Qqbar &peak) {
  using Out = std::optional<std::vector<XId>>;
  MARBLE_TRY(roots, chosen_roots(x, p, peak));
  if (!roots) {
    return Out();
  }
  const std::vector<Chosen> &chosen = *roots;
  // T by its real factors: a real root alone, a pair of conjugate roots as z² − 2·Re ρ·z + |ρ|²
  Poly t{x.number(Rational(1))};
  for (const Chosen &c : chosen) {
    const int side = qqbar_sgn_im(c.root.get());
    if (side < 0) {
      continue; // taken with its conjugate
    }
    const XId node = x.algebraic().node(c.root, c.place);
    if (side == 0) {
      for (std::uint64_t i = 0; i < c.multiplicity; ++i) {
        t = times_linear(x, t, node);
      }
      continue;
    }
    Qqbar conjugate;
    qqbar_conj(conjugate.get(), c.root.get());
    const bool paired = std::ranges::any_of(chosen, [&](const Chosen &o) {
      return qqbar_equal(o.root.get(), conjugate.get()) != 0 && o.multiplicity == c.multiplicity;
    });
    if (!paired) {
      return Out();
    }
    MARBLE_TRY(re, x.algebraic().part(node, ExactExprs::Algebraic::Kind::re));
    MARBLE_TRY(modulus, x.algebraic().part(node, ExactExprs::Algebraic::Kind::abs2));
    const XId s = x.mul(x.number(Rational(2)), re);
    for (std::uint64_t i = 0; i < c.multiplicity; ++i) {
      t = times_quadratic(x, t, s, modulus);
    }
  }
  if (t.size() != p.span + 1) {
    return Out(); // a root whose conjugate was not chosen
  }
  return Out(std::move(t));
}

} // namespace marble::math::circulant
