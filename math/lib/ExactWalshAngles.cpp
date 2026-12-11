// A multiplexed rotation's Walsh angles as values defined by their enclosures (ExactExpr.h: walsh_angles): W[m] =
// (1/n)·Σ_j (−1)^popcount(j & m)·θ_j is walsh_angle(L, m), L = angle_list(θ_0, …, θ_{n−1}) one node for the list, so
// that a report's text states the list once (`#k`) and each angle as walsh_angle(#k, m), which a reader evaluates as
// that sum. Its enclosure at a precision is the m-th of the Walsh transform of the θ's balls (WalshTransform.h): the n
// balls are read once and transformed once for every m, so no expression is made for a butterfly and a reader of W[m]
// reads one node; its class, its sign and its written double come from its ball, refined as the decider refines any
// value's.

#include <bit>
#include <optional>
#include <vector>

#include <flint/acb.h>
#include <flint/arb.h>

#include "ExactDecider.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/WalshTransform.h"

namespace marble::math {

std::vector<std::pair<XId, bool>> ExactExprs::walsh_angles(std::span<const XId> angles,
                                                           std::span<const std::uint64_t> at) {
  Decider &d = decider();
  // Both functions are registered once (the first registration of a name stands); neither has a value of numbers: the
  // decider encloses walsh_angle(L, m) from L's angles (Decider::walsh_angle_ball), and a list is no number.
  const auto none = [](std::span<const Integer>, long) -> std::optional<RealBall> { return std::nullopt; };
  if (!d.walsh_angle_function || !d.angle_list_function) {
    d.walsh_angle_function = defined("walsh_angle", none);
    d.angle_list_function = defined("angle_list", none);
  }
  const std::uint32_t angleFunction = *d.walsh_angle_function;
  // made as call() makes a defined value's call, which no host function folds
  const XId list = make(Node{.op = XOp::call, .args = {angles.begin(), angles.end()}, .leaf = *d.angle_list_function});
  std::vector<std::pair<XId, bool>> out;
  out.reserve(at.size());
  for (const std::uint64_t m : at) {
    if (!check_for_compilation_stop(ctx_)) {
      return {};
    }
    const XId index = number(Rational(Integer(static_cast<std::int64_t>(m))));
    const XId angle = make(Node{.op = XOp::call, .args = {list, index}, .leaf = angleFunction});
    out.emplace_back(angle, d.walsh_angle_near_a_quarter(angle));
  }
  return out;
}

bool ExactExprs::Decider::walsh_angle_near_a_quarter(XId c) {
  for (const std::int64_t bits : kEnclosureBits) {
    const std::optional<RealBall> ball = walsh_angle_ball(c, bits);
    if (!ball) {
      return true;
    }
    arb_t quarter;
    arb_t quarters;
    arb_init(quarter);
    arb_init(quarters);
    arb_const_pi(quarter, bits);
    arb_mul_2exp_si(quarter, quarter, -2);
    arb_div(quarters, ball->raw(), quarter, bits);
    // the integers inside the ball, as rotation_by_enclosure reads them; none where it is not finite
    const std::optional<IntegerEnds> inside =
        integer_ends(quarters, bits, exprs.context().budget().number_bits, ARF_RND_CEIL, ARF_RND_FLOOR);
    arb_clear(quarter);
    arb_clear(quarters);
    if (inside && inside->upper < inside->lower) {
      return false; // no multiple of π/4 in the ball
    }
  }
  return true;
}

std::optional<RealBall> ExactExprs::Decider::walsh_angle_ball(XId c, std::int64_t bits) {
  const Node &angle = exprs.node(c);
  if (angle.op != XOp::call || angle.leaf != walsh_angle_function || angle.args.size() != 2) {
    return std::nullopt;
  }
  const XId listId = angle.args[0];
  const Node &list = exprs.node(listId);
  const std::uint64_t n = list.args.size();
  const std::optional<Rational> index = exprs.rational(angle.args[1]);
  if (list.op != XOp::call || list.leaf != angle_list_function || !index || !index->is_integer()) {
    return std::nullopt;
  }
  const std::optional<std::uint64_t> m = index->numerator().as_natural_at_most(n - 1);
  if (!m || !std::has_single_bit(n)) {
    return std::nullopt;
  }
  std::map<std::int64_t, std::vector<RealBall>> &byPrecision = walsh_transforms[listId.value];
  auto done = byPrecision.find(bits);
  if (done == byPrecision.end()) {
    std::vector<RealBall> angleBalls(n);
    for (std::uint64_t j = 0; j < n; ++j) {
      if (!check_for_compilation_stop(exprs.context())) {
        return std::nullopt;
      }
      const XId theta = list.args[j]; // the deque keeps the list where it is while enclosures make nodes
      const acb_struct *z = enclose(theta, bits).get();
      if (acb_is_finite(z) == 0 || (arb_is_zero(acb_imagref(z)) == 0 && real_by_form(theta) != Truth::yes)) {
        return std::nullopt;
      }
      arb_set(angleBalls[j].raw(), acb_realref(z));
    }
    if (!exprs.context().spend_ops(walsh_transform_ops(n, static_cast<std::uint64_t>(bits)),
                                   "transforming the Walsh angles' enclosures")) {
      return std::nullopt;
    }
    std::optional<std::vector<RealBall>> transform =
        walsh_transform_divided_by_n(std::move(angleBalls), bits, exprs.context());
    if (!transform) {
      return std::nullopt;
    }
    done = byPrecision.emplace(bits, std::move(*transform)).first;
  }
  return done->second[*m];
}

} // namespace marble::math
