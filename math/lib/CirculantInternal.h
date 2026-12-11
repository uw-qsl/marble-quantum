#pragma once

// The symbol route's parts (Circulant.h): the stencil as integer polynomials, the supremum's number, the real
// polynomial T of the Fejér–Riesz factor, and the rotations. Internal to math/lib.

#include <optional>
#include <vector>

#include "ExactAlgebraic.h"
#include "Flint.h"
#include "marble/math/Circulant.h"

namespace marble::math::circulant {

// The stencil as c̃(z) = D·Σ_j c_(dmin + j)·z^j, D the least common denominator (so c̃ has integer coefficients), and
// Q̃(x) = |c̃(e^(iθ))|² as a polynomial in x = cos θ: b₀ + 2·Σ_(k≥1) b_k·T_k(x), b_k = Σ_j c̃_j·c̃_(j+k).
struct Prepared {
  std::int64_t shift = 0;
  std::uint64_t span = 0; // L = dmax − dmin
  Integer scale;          // D
  detail::IntPoly c;
  detail::IntPoly q;
  // ε = +1 or −1 where c̃_(L−j) = ε·c̃_j for every j (the stencil is symmetric or antisymmetric about its middle), else 0
  int symmetry = 0;
};
// None for no terms. Check the fixed index representation and stencil_span before charging polynomial preparation.
std::expected<std::optional<Prepared>, Error> prepare(const ExactExprs &x, const Stencil &stencil);

// Charges `ops` to the compilation's meter, before the work they price runs.
std::expected<void, Error> spend(const ExactExprs &x, SaturatingCount ops, std::string_view what);

// A and A² from the peak (D²·A²): the number and its root.
SymbolSupremum supremum_of(ExactExprs &x, const Prepared &p, const Qqbar &peak);

// max over [−1, 1] of Q̃, exactly: a number of qqbar (D²·A²). The endpoints and the roots of Q̃′ in (−1, 1).
std::expected<Qqbar, Error> peak(const ExactExprs &x, const Prepared &p);

// A root inside the unit circle, or half of the multiplicity of one on it: its place in T.
struct Chosen {
  Qqbar root;
  std::uint32_t place = 0; // among its minimal polynomial's roots (N's irreducible factor is its minimal polynomial)
  std::uint64_t multiplicity = 1;
};
// The most bits of a coefficient (at least 1).
inline std::uint64_t poly_bits(const detail::IntPoly &p) {
  std::uint64_t bits = 1;
  for (slong i = 0; i <= p.degree(); ++i) {
    bits = std::max<std::uint64_t>(bits, fmpz_bits(fmpz_poly_get_coeff_ptr(p.get(), i)));
  }
  return bits;
}
// The chosen roots of z^L·(1 − |P|²): those of N(z), an integer polynomial, that belong to this peak, inside the
// circle and half of those on it; nullopt where the multiplicities do not account for all 2L roots. `peak` is
// peak()'s.
std::expected<std::optional<std::vector<Chosen>>, Error> chosen_roots(const ExactExprs &x, const Prepared &p,
                                                                      const Qqbar &peak);

// T, the monic real polynomial of degree L whose roots are the inside half of the roots of z^L·(1 − |P|²), so that
// 1 − |P|² = κ²|T|² on the circle; its coefficients lowest first as real expressions; nullopt where the roots are not
// resolved. `peak` is peak()'s.
std::expected<std::optional<std::vector<XId>>, Error> inside_factor(ExactExprs &x, const Prepared &p,
                                                                    const Qqbar &peak);

// The rotations of the signal processing for P = c̃/(D·A) and Q = κT, by layer stripping: G₀ first, then G₁ to G_L;
// nullopt where a quantity it divides by is not proved positive.
std::expected<std::optional<std::vector<XId>>, Error> rotations(ExactExprs &x, const Prepared &p, XId alpha,
                                                                const std::vector<XId> &t);

} // namespace marble::math::circulant
