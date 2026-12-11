#pragma once

// Stars: a family Σ_S (−iγ0(H(S)))·B(S) with B(S) = Σ_j r_j P_j(S), read from an anchored family's products of gates
// (ProductsOfGatesWithEarlierQubitSigns.h; physicists: Majorana words, Jordan–Wigner's γ0(p) = Z below p · X on p,
// γ1(p) the same with Y, Z(p) = −iγ0(p)γ1(p)). Every product is headed by its first gate γ0(h):
// c·γ0(h)·R = (−iγ0(h))·(i c R). The products over a smaller tuple (an on-site product over the lanes of a site,
// Z(↑)Z(↓)) are split evenly among the lanes' stars (AnchoredStarsRead.cpp).
// Where the members of one star pairwise anticommute and anticommute with the head, B(S)² = ‖r‖²·I, so
// V(S) = (−iγ0(H))·B(S)/‖r‖ is a reflection and SELECT = Σ_S |S⟩⟨S| ⊗ V(S) at α = |S|·‖r‖₂, which is exact since
// an anticommuting sum has σ₁(B) = ‖r‖₂. The lowering on a two-dimensional torus is permute–act–unpermute: group
// trees and a root network bring the sites of the star's window to fixed target sites, where a rotation cascade
// turns one member into the normalized sum (AnchoredStarsLower.cpp, StarsNetwork.cpp).

#include <vector>

#include "Construct/ProductsOfGatesWithEarlierQubitSigns.h"

namespace marble::construct {

// The star's tuple's digits, in the head's order: the lane (extent 2: the spin), then the sites' two axes (one extent
// L), so that the mode is lane·L² + x·L + y: the order the network and the lemma's forms read (StarsNetwork.h,
// StarsPauli.h).
inline constexpr std::size_t kLaneDigit = 0;
inline constexpr std::size_t kXDigit = 1;
inline constexpr std::size_t kYDigit = 2;

// A member gate's offset from the head: in sites (dx, dy), in lanes, and which gate (`isY`: a Y, γ1; else an X, γ0).
struct StarSite {
  std::int64_t dx = 0;
  std::int64_t dy = 0;
  std::int64_t lane = 0;
  bool isY = false;
  friend bool operator==(const StarSite &, const StarSite &) = default;
};

// The stars: each member r_j·P_j, P_j = phase·Π gates Hermitian (phase i^(k(k−1)/2 mod 2) for k gates), r_j real.
struct TranslationsOfPauliMembers {
  std::vector<math::PolyId> extents;        // the star's tuple: (2, L, L)
  std::vector<math::XId> weights;           // each member's r
  std::vector<std::vector<StarSite>> sites; // each member's gates as offsets from the head
};

// Whether the members pairwise anticommute and anticommute with the head (|A||B| − |A ∩ B| odd; a gate is its offsets,
// the window's sites apart where the stars apply), with no gate twice in a member (AnchoredStarsCheck.cpp).
bool anticommute(const std::vector<std::vector<StarSite>> &members);

// Read real Pauli members relative to a common X head on the two-lane torus.
mlir::FailureOr<std::optional<TranslationsOfPauliMembers>>
readMembersInCommonFrame(MatchContext &cx, const std::vector<GateProduct> &products);

} // namespace marble::construct
