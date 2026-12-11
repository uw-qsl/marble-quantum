// The stars network's gate counts for the lemma, as closed expressions in L valid at every L = 2^b ≥ 4, so the trees
// that grow with L are priced without being built: the root network's site exchanges, the trees', the chains' ANDs,
// and one direction's Cliffords.

#include <ranges>

#include "Construct/StarsNetwork.h"
#include "Construct/StarsPauli.h"

namespace marble::construct {

using math::XId;

std::uint64_t StarsNetwork::rootExchanges(const std::vector<Site> &targets) {
  return static_cast<std::uint64_t>(
      std::ranges::count_if(rootSteps(targets), [](const Step &s) { return s.kind == Kind::exchange; }));
}

XId StarsNetwork::treeExchanges(math::ExactExprs &x, XId L) {
  const auto n = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  const auto groups = static_cast<std::int64_t>(kGroups.size());
  const XId q = x.quotient(L, n(groups));
  return x.mul(n(groups * groups), x.sub(x.mul(q, q), n(1)));
}

XId StarsNetwork::chainAnds(math::ExactExprs &x, XId L) {
  // each axis: [z0 = 0] and [z0 = 3], and the three groups' chains of m − 1 (m = w(L) − 2): 6m − 2 from L = 8
  const auto n = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  return x.mul(x.positive(x.sub(L, n(7))), x.sub(x.mul(n(6), x.width(L)), n(14)));
}

XId StarsNetwork::cliffords(math::ExactExprs &x, XId L, const std::vector<Site> &targets) {
  const auto n = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  const XId m = x.sub(x.width(L), n(2));
  const XId q = x.quotient(L, n(4));
  const XId q2 = x.mul(q, q);
  // each group's tree on each lane: Q² − 1 transpositions, 2mQ²L + 2mQ − Q² + 1 modes between them in all (layer t < m
  // of the Q²/2^(t+1) exchanges 4·2^t·L − 1 apart, layer m + t of the Q/2^(t+1) 4·2^t − 1 apart); none at L = 4
  const XId between = x.add(
      std::vector<XId>{x.mul(std::vector<XId>{n(2), m, q2, L}), x.mul(std::vector<XId>{n(2), m, q}), x.neg(q2), n(1)});
  const auto groups = static_cast<std::int64_t>(kGroups.size());
  std::vector<XId> parts{x.mul(n(2 * groups * groups), x.add(x.mul(n(kTransposition), x.sub(q2, n(1))), between))};
  // the moves: X before and after each moving group's trees, Y around each tree of those; m CNOTs each
  const auto moving = static_cast<std::int64_t>(kMoving.size());
  parts.push_back(x.mul(n(2 * moving * (1 + groups)), m));
  Form root;
  for (const Step &s : rootSteps(targets)) {
    switch (s.kind) {
    case Kind::exchange: { // two lanes, the modes between (Δx·L + Δy apart, |Δy| < 4 ≤ L)
      auto dx = static_cast<std::int64_t>(s.a.x) - static_cast<std::int64_t>(s.b.x);
      auto dy = static_cast<std::int64_t>(s.a.y) - static_cast<std::int64_t>(s.b.y);
      if (dx < 0 || (dx == 0 && dy < 0)) {
        dx = -dx;
        dy = -dy;
      }
      root.b += 2 * dx;
      root.c += 2 * (kTransposition + dy - 1);
      break;
    }
    case Kind::laneExchange: // the modes L² apart
      root.a += 1;
      root.c += kTransposition - 1;
      break;
    case Kind::cnot:
      root.c += 1;
      break;
    case Kind::move:
      break;
    }
  }
  parts.push_back(root.at(x, L));
  return x.add(parts);
}

} // namespace marble::construct
