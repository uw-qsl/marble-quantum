#pragma once

// A witness vector and the closed forms of its quotient: a
// tensor product of one profile per component, x(i) = taper(i)·e^(2πi·turn·i) on the component's range, a polynomial
// taper in the index times a character at a fraction of the turn (turn 0 is the uniform vector, 1/2 the alternating
// one). yᴴMx is a sum over a comprehension's terms (EntryTerms.h) of closed-form sums, and the quotient |xᴴMx|/‖x‖²
// is at most σ₁(M).

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "Certify/EntryTerms.h"
#include "Certify/Failures.h"
#include "Certify/PolySums.h"

namespace marble::certify {

struct Profile {
  math::Rational turn; // z = e^(2πi·turn), in [0, 1)
  IndexPoly taper;     // real coefficients, ascending in the index
  // The indices the vector is nonzero on, lower ≤ i < upper (a box read off the program's predicate), inside the
  // range; none: the whole range.
  std::optional<std::pair<math::PolyId, math::PolyId>> support;
  std::string name; // for the report: "alternating", "uniform, tapered (i + 1)(N − i)", …
};
using Witness = std::vector<Profile>;

// A witness's identity, for memos: its polynomials' ids (interned in one context, equal polynomials one id).
std::string key(const Witness &w);

// Σ_(i ∈ support) taper_y(i)·taper_x(i) of two profiles of one turn and one support (the Gram entry of a component),
// over [0, extent) where they have none; none where the turns or supports differ.
std::optional<math::PolyId> overlap(math::Context &ctx, Failures &failures, math::PolyId extent, const Profile &left,
                                    const Profile &right);

// yᴴMx for M with these entries, y = `left` and x = `right`, of one turn on each component (the character of a
// pairing's sum cancels; a separation's sums are geometric, so its components are uniform): Σ_terms c·Π_components of
// the pairing's z^d·Σ_(i ∈ [lower, upper)) taper_y(i)·row^a·column^b·taper_x(i + d), or the separation's product of the
// two sums. None where a sum is refused or a turn unlike.
std::optional<math::XId> bilinear(math::ExactExprs &x, Failures &failures, const Entries &entries, const Witness &left,
                                  const Witness &right);

// ⟨y, x⟩ = Π_components Σ_(i < extent) taper_y(i)·taper_x(i), for y and x of one turn, as a polynomial in the
// parameters.
std::optional<math::PolyId> inner(math::Context &ctx, Failures &failures, const std::vector<math::PolyId> &extents,
                                  const Witness &left, const Witness &right);

// The indices [lower, upper) the profile lives on: its support, else the whole of a component of this extent.
std::pair<math::PolyId, math::PolyId> rangeOf(math::Context &ctx, const Profile &p, math::PolyId extent);

// Which side of yᴴMx a profile's entry is read for: x's, taper(v)·e^(2πi·turn·v), or yᴴ's, its conjugate.
enum class Side : std::uint8_t { column, row };
// The profile's entry at the index v on that side: 0 outside its support; none where the support's ends are not
// numbers or the taper's value is refused.
std::optional<math::XId> entryAt(math::ExactExprs &x, Failures &failures, const Profile &p, std::int64_t v, Side side);

} // namespace marble::certify
