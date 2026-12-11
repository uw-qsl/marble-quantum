#include <format>

#include "Construct/TranslatedPauliRegisters.h"
#include "Select/Combinators.h"

namespace marble::construct {

using math::XId;

// The cascade: groups (carrier, weight, W's rotations in the circuit's order) paired in rounds, W_{A∪B} = W_A·W_B·R
// with R at θ = atan(w_B/w_A), so that W turns the carrier into the group's normalized sum.
BalancedPauliRotations balancePauliRotations(math::ExactExprs &x, const std::vector<std::size_t> &kept,
                                             const std::vector<XId> &moduli) {
  struct Group {
    std::size_t carrier;
    XId weight;
    std::vector<StarRotation> order;
  };
  std::vector<Group> groups;
  groups.reserve(kept.size());
  for (std::size_t k = 0; k < kept.size(); ++k) {
    groups.push_back(Group{.carrier = kept[k], .weight = moduli[k], .order = {}});
  }
  while (groups.size() > 1) {
    std::vector<Group> next;
    for (std::size_t i = 0; i < groups.size(); i += 2) {
      if (i + 1 == groups.size()) {
        next.push_back(std::move(groups[i]));
        continue;
      }
      Group &a = groups[i];
      Group &b = groups[i + 1];
      Group joined{
          .carrier = a.carrier,
          .weight = x.sqrt(x.add(x.mul(a.weight, a.weight), x.mul(b.weight, b.weight))),
          .order = {StarRotation{.a = a.carrier, .b = b.carrier, .theta = x.atan(x.quotient(b.weight, a.weight))}}};
      joined.order.insert(joined.order.end(), b.order.begin(), b.order.end());
      joined.order.insert(joined.order.end(), a.order.begin(), a.order.end());
      next.push_back(std::move(joined));
    }
    groups = std::move(next);
  }
  return {.carrier = groups.front().carrier, .rotations = std::move(groups.front().order)};
}

// The local action's Cliffords (the old lemma's terms, one step at a time): a rotation's basis changes and CNOT
// ladder, one direction (H on an X both ways, S† H and H S on a Y; the parity's ladder both ways over the support).
XId rotationCliffords(math::ExactExprs &x, const TranslatedPauliOperands &data, XId L, std::size_t index) {
  Form sum;
  const auto add = [&](const Form &f, std::int64_t times) {
    sum.a += times * f.a;
    sum.b += times * f.b;
    sum.c += times * f.c;
  };
  const StarRotation &r = data.balanced.rotations[index];
  std::vector<GateWithEarlierQubitSignInWindow> gates = memberGatesInWindow(data, r.b);
  const std::vector<GateWithEarlierQubitSignInWindow> a = memberGatesInWindow(data, r.a);
  gates.insert(gates.end(), a.begin(), a.end());
  const Product q = product(gates);
  add(q.zs, 2);
  add(Form{.a = 0, .b = 0, .c = (2 * q.xs) + (4 * q.ys) + (2 * (q.xs + q.ys)) - 2}, 1);
  return sum.at(x, L);
}

// A Pauli's Cliffords under the root (a Y as S†, CNOT, S): of the carrier member or of the head.
XId pauliCliffords(math::ExactExprs &x, const std::vector<GateWithEarlierQubitSignInWindow> &gates, XId L) {
  const Product g = product(gates);
  Form sum = g.zs;
  sum.c += g.xs + (3 * g.ys);
  return sum.at(x, L);
}

std::vector<GateWithEarlierQubitSignInWindow> memberGatesInWindow(const TranslatedPauliOperands &data, std::size_t j) {
  std::vector<GateWithEarlierQubitSignInWindow> out;
  for (const StarSite &s : data.members[j]) {
    const Site site = siteInWindow(s, data.head);
    out.push_back(GateWithEarlierQubitSignInWindow{
        .lane = static_cast<std::uint64_t>(s.lane), .x = site.x, .y = site.y, .isY = s.isY});
  }
  return out;
}

int memberPhase(const TranslatedPauliOperands &data, std::size_t j, int product) {
  const std::size_t k = data.members[j].size();
  return (product + ((k * (k - 1) / 2) % 2 == 0 ? 0 : 1) + (data.negative[j] ? 2 : 0)) % 4;
}

std::optional<MissingPrice> TranslatedPauliOperands::missingPrice(math::ExactExprs &exact,
                                                                  const math::Names &names) const {
  // L read exactly, whatever its size (a power past the bits budget by its exponent): a side not read so is no side
  // the route is known to apply at
  const std::expected<math::XId, math::Error> L = exact.at(exact.size(extents[kXDigit]), names, math::Powers::open);
  const std::optional<std::optional<math::Integer>> b = L ? exact.two_power(*L) : std::nullopt;
  if (!b || !*b || **b < math::Integer(2)) {
    const auto extent = extents[kXDigit];
    const std::string side = exact.context().text(extent);
    const auto parameter = exact.context().as_symbol(extent);
    const bool selectable = parameter && exact.context().data(*parameter).kind == math::SymbolKind::param;
    return MissingPrice::forPremise(
        b ? math::Truth::no : math::Truth::unknown,
        std::format("the stars' network needs {} to be a power of two of at least 4 (here {})", side,
                    L ? exact.text(*L) : L.error().message),
        selectable ? std::format("The stars network applies when {} is a power of two of at least 4.", side) : "");
  }
  return std::nullopt;
}

} // namespace marble::construct
