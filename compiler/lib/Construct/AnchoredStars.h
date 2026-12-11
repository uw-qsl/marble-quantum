#pragma once

// The stars' leaf (Stars.h): its plan read from the anchored family's monomials (AnchoredStarsRead.cpp), its cascade,
// its lemma (AnchoredStars.cpp) and its circuit (AnchoredStarsLower.cpp).

#include "Construct/RegisterCircuit.h"
#include "Construct/Stars.h"
#include "Construct/StarsNetwork.h"
#include "Construct/StarsPauli.h"

namespace marble::construct {

// A rotation of the cascade, e^((θ/2)·P_b P_a): it turns the carrier P_a into cos θ·P_a + sin θ·P_b.
struct StarRotation {
  std::size_t a = 0;
  std::size_t b = 0;
  math::XId theta;
  friend bool operator==(const StarRotation &, const StarRotation &) = default;
};

struct BalancedPauliRotations {
  std::size_t carrier;
  std::vector<StarRotation> rotations;
  friend bool operator==(const BalancedPauliRotations &, const BalancedPauliRotations &) = default;
};

// Which Pauli word of a star's window a found matrix holds (StepFormsManyBody.h's TorusPauli).
enum class TorusPauliRole : std::uint8_t { rotation, carrier, head };

struct TranslatedPauliOperands {
  std::vector<math::PolyId> extents;
  math::XId width;
  std::vector<Site> targets;
  Site head;
  std::vector<std::vector<StarSite>> members;
  BalancedPauliRotations balanced;
  std::vector<bool> negative;

  [[nodiscard]] std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names) const;
  friend bool operator==(const TranslatedPauliOperands &, const TranslatedPauliOperands &) = default;
};

[[nodiscard]] inline Site siteInWindow(const StarSite &site, Site head) {
  return {.x = static_cast<std::uint64_t>(site.dx + static_cast<std::int64_t>(head.x)),
          .y = static_cast<std::uint64_t>(site.dy + static_cast<std::int64_t>(head.y))};
}

// The member j's gates in the lane-0 frame (the anchor at the site (1, 1)), and its operator's phase there: the
// gates' product's, i where k(k − 1)/2 is odd for k gates (Hermitian), −1 for a negative weight.
std::vector<GateWithEarlierQubitSignInWindow> memberGatesInWindow(const TranslatedPauliOperands &data, std::size_t j);
int memberPhase(const TranslatedPauliOperands &data, std::size_t j, int product);

// The local action's Cliffords one step at a time (the stars' lemma): one direction of the cascade's rotation `index`;
// a Pauli word's under the root (the carrier member's gates, or the head's).
math::XId rotationCliffords(math::ExactExprs &exact, const TranslatedPauliOperands &data, math::XId L,
                            std::size_t index);
math::XId pauliCliffords(math::ExactExprs &exact, const std::vector<GateWithEarlierQubitSignInWindow> &gates,
                         math::XId L);

// Pair the retained Pauli coefficients in balanced rounds, saving a carrier and its exact rotations.
BalancedPauliRotations balancePauliRotations(math::ExactExprs &exact, const std::vector<std::size_t> &kept,
                                             const std::vector<math::XId> &moduli);

} // namespace marble::construct
