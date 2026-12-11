#pragma once

// What the Walsh-sum header reads of a window or a group of the weight, as expressions in the parameters (which the
// circuit evaluates at the target): each window's preparation, the groups' weights and phases.

#include "Construct/Registers.h"
#include "Construct/SignProducts.h"
#include "marble/math/ExactExpr.h"

namespace marble::construct {

using ::marble::declaration::SignProduct;
using ::marble::declaration::SignWindow;

// A window form F = c0 + u·Σ_b r^b z_b prepared on a head qubit h and an index register j: h = 0 for c0, h = 1 and
// j = b for the bit b, with probabilities |c0| : |u|·r^b over `weight` = |c0| + |u|·Σ_b r^b. A pure window (c0 = 0
// by its form) has no head: j alone, with probabilities r^b.
struct WalshSlot {
  bool headed;                    // c0 is not 0 by its form
  math::XId sum;                  // Σ_{b<n} r^b
  math::XId weight;               // |c0| + |u|·sum
  math::XId theta;                // the head's Ry: cos²(θ/2) = |c0| / weight
  math::XId width;                // w(n), the index register's qubits
  std::optional<math::XId> phase; // arg u − arg c0 on the window branch; none where 0 by its form
};
WalshSlot slotOf(math::ExactExprs &x, const SignWindow &form);

// The group's weight in α (without the closed factor c): |coef|·extent·Π slot weights.
math::XId groupWeight(math::ExactExprs &x, const SignProduct &group);
// The group's phase under its selection: arg coef, + arg c0 of each headed form and arg u of each pure one (the headed
// forms' window branch has its own, the slot's); none where 0 by its form.
std::optional<math::XId> groupPhase(math::ExactExprs &x, const SignProduct &group);

} // namespace marble::construct

namespace marble::declaration {

// The unscaled sum of window magnitudes, and the weight of the product's selection state.
[[nodiscard]] math::XId sign_window_mass(math::ExactExprs &exact, const SignWindow &window);
[[nodiscard]] math::XId sign_product_weight(math::ExactExprs &exact, const SignProduct &product);
// The product's phase under its selection (none where 0 by its form), and a window's slot (head, sum, weight, theta,
// width and phase of its prepared state).
[[nodiscard]] std::optional<math::XId> sign_product_phase(math::ExactExprs &exact, const SignProduct &product);
[[nodiscard]] construct::WalshSlot sign_window_slot(math::ExactExprs &exact, const SignWindow &window);

} // namespace marble::declaration
