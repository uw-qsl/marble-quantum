#include "Construct/Uniform.h"

#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

std::vector<select::GateGroup> uniformGroups(math::ExactExprs &x, math::XId m, math::XId times) {
  const math::XId zero = x.number(math::Rational(0));
  const math::XId one = x.number(math::Rational(1));
  const math::XId two = x.number(math::Rational(2));
  const math::XId pc = x.popcount(m);
  const auto count = [&](math::XId e) { return x.mul(times, x.max(zero, e)); };
  return {
      select::GateGroup{.kind = select::GateKind::h, .count = count(x.tz(m))},
      select::GateGroup{
          .kind = select::GateKind::h, .controls = 1, .count = count(x.sub(x.sub(x.width(m), one), x.tz(m)))},
      select::GateGroup{.kind = select::GateKind::ry,
                        .count = x.mul(times, x.sub(x.max(zero, x.sub(pc, one)), x.max(zero, x.sub(pc, two))))},
      select::GateGroup{.kind = select::GateKind::ry, .controls = 1, .count = count(x.sub(pc, two))},
  };
}

std::vector<select::GateGroup> stateGroups(math::ExactExprs &x, bool geometric, math::XId n, math::XId times) {
  std::vector<select::GateGroup> groups = uniformGroups(x, n, times);
  if (geometric) {
    for (select::GateGroup &g : groups) {
      g.kind = g.kind == select::GateKind::h ? select::GateKind::ry : g.kind;
    }
  }
  return groups;
}

std::vector<select::GateGroup> tableStateGroups(math::ExactExprs &x, const circuit::TableAngles &angles,
                                                math::XId times) {
  std::vector<select::GateGroup> groups;
  if (angles.negative) {
    groups.push_back(select::GateGroup{.kind = select::GateKind::gphase, .angle = x.pi(), .count = times});
  }
  for (std::size_t level = 0; level < angles.levels.size(); ++level) {
    for (const math::XId angle : circuit::walshAngles(x, angles.levels[level])) {
      groups.push_back(select::GateGroup{.kind = select::GateKind::ry, .angle = angle, .count = times});
    }
    if (level > 0) {
      const math::XId cnots = x.number(math::Rational(static_cast<std::int64_t>(angles.levels[level].size())));
      groups.push_back(
          select::GateGroup{.kind = select::GateKind::x, .controls = 1, .count = x.mul(times, cnots), .cancels = true});
    }
  }
  return groups;
}

void uniformState(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<math::Integer> extents,
                  bool inverse) {
  const std::vector<std::vector<circuit::Qubit>> parts = components(reg, extents);
  for (std::size_t k = 0; k < extents.size(); ++k) {
    circuit::uniform(b, parts[k], extents[k], inverse);
  }
}

} // namespace marble::construct
