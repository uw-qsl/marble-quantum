// The Walsh-sum plan: the per-window preparation, group weights and phases that the lemma and the circuit both read.

#include "Construct/WalshSumPlan.h"

namespace marble::construct {

using math::XId;

WalshSlot slotOf(math::ExactExprs &x, const SignWindow &f) {
  const XId one = x.number(math::Rational(1));
  const XId sum = f.doubling ? x.sub(x.pow(x.number(math::Rational(2)), f.n), one) : f.n;
  const XId weight = x.add(x.abs(f.c0), x.mul(x.abs(f.u), sum));
  const XId theta = x.mul(x.number(math::Rational(2)), x.acos(x.sqrt(x.quotient(x.abs(f.c0), weight))));
  const bool headed = x.is_zero(f.c0) != math::Truth::yes;
  const XId turn = headed ? x.sub(x.arg(f.u), x.arg(f.c0)) : x.number(math::Rational(0));
  return WalshSlot{.headed = headed,
                   .sum = sum,
                   .weight = weight,
                   .theta = theta,
                   .width = x.width(f.n),
                   .phase = x.is_zero(turn) == math::Truth::yes ? std::nullopt : std::optional(turn)};
}

XId groupWeight(math::ExactExprs &x, const SignProduct &g) {
  std::vector<XId> factors{x.abs(g.coef), g.extent};
  for (const SignWindow &f : g.forms) {
    factors.push_back(slotOf(x, f).weight);
  }
  return x.mul(factors);
}

std::optional<XId> groupPhase(math::ExactExprs &x, const SignProduct &g) {
  std::vector<XId> turns{x.arg(g.coef)};
  for (const SignWindow &f : g.forms) {
    turns.push_back(x.arg(slotOf(x, f).headed ? f.c0 : f.u));
  }
  const XId turn = x.add(turns);
  return x.is_zero(turn) == math::Truth::yes ? std::nullopt : std::optional(turn);
}

} // namespace marble::construct

namespace marble::declaration {

math::XId sign_window_mass(math::ExactExprs &exact, const SignWindow &window) {
  return construct::slotOf(exact, window).sum;
}

math::XId sign_product_weight(math::ExactExprs &exact, const SignProduct &product) {
  return construct::groupWeight(exact, product);
}

std::optional<math::XId> sign_product_phase(math::ExactExprs &exact, const SignProduct &product) {
  return construct::groupPhase(exact, product);
}

construct::WalshSlot sign_window_slot(math::ExactExprs &exact, const SignWindow &window) {
  return construct::slotOf(exact, window);
}

} // namespace marble::declaration
