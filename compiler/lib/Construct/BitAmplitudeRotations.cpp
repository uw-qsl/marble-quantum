#include "Construct/BitAmplitudeRotations.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

using math::XId;

std::vector<XId> bitThetas(math::ExactExprs &x, XId g0, XId g1) {
  const XId a = x.max(x.abs(g0), x.abs(g1));
  const XId two = x.number(math::Rational(2));
  return {x.mul(two, x.acos(x.quotient(g0, a))), x.mul(two, x.acos(x.quotient(g1, a)))};
}

void bitLemma(math::ExactExprs &x, llvm::ArrayRef<XId> theta, XId times, bool classify, select::Inventory &inventory) {
  for (const XId angle : circuit::walshAngles(x, theta)) {
    inventory.groups.push_back(classify
                                   ? select::GateGroup{.kind = select::GateKind::ry, .angle = angle, .count = times}
                                   : select::GateGroup{.kind = select::GateKind::ry, .count = times});
  }
  inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::x, .controls = 1, .count = x.mul(x.number(math::Rational(2)), times), .cancels = true});
}

} // namespace marble::construct
