// The circuit passes' generic reading and rewriting of a gate op, whatever its kind (PassGates.h).

#include "PassGates.h"

#include "llvm/ADT/StringMap.h"

#include <algorithm>
#include <array>

#include "llvm/ADT/TypeSwitch.h"

#include "marble/Circuit/Builder.h"
#include "marble/math/Sorting.h"

namespace marble::circuit::passes {
namespace {

Kind kindOf(mlir::Operation *op) {
  return llvm::TypeSwitch<mlir::Operation *, Kind>(op)
      .Case<XOp>([](auto) { return Kind::x; })
      .Case<ZOp>([](auto) { return Kind::z; })
      .Case<HOp>([](auto) { return Kind::h; })
      .Case<SOp>([](auto) { return Kind::s; })
      .Case<SdgOp>([](auto) { return Kind::sdg; })
      .Case<TOp>([](auto) { return Kind::t; })
      .Case<TdgOp>([](auto) { return Kind::tdg; })
      .Case<SwapOp>([](auto) { return Kind::swap; })
      .Case<RyOp>([](auto) { return Kind::ry; })
      .Case<RzOp>([](auto) { return Kind::rz; })
      .Case<PhaseOp>([](auto) { return Kind::phase; })
      .Case<GPhaseOp>([](auto) { return Kind::gphase; })
      .Case<AndOp>([](auto) { return Kind::andGate; })
      .Default([](auto) { return Kind::unand; });
}

} // namespace

bool isGate(mlir::Operation *op) {
  return mlir::isa<XOp, ZOp, HOp, SOp, SdgOp, TOp, TdgOp, SwapOp, RyOp, RzOp, PhaseOp, GPhaseOp, AndOp, UnandOp>(op);
}
bool diagonal(Kind k) {
  return k == Kind::z || k == Kind::s || k == Kind::sdg || k == Kind::t || k == Kind::tdg || k == Kind::rz ||
         k == Kind::phase || k == Kind::gphase;
}
bool ordinary(Kind k) { return k != Kind::andGate && k != Kind::unand && k != Kind::gphase; }
Kind inverse(Kind k) {
  if (k == Kind::s || k == Kind::sdg) {
    return k == Kind::s ? Kind::sdg : Kind::s;
  }
  if (k == Kind::t || k == Kind::tdg) {
    return k == Kind::t ? Kind::tdg : Kind::t;
  }
  return k;
}

namespace {

std::expected<std::optional<math::Integer>, math::Error>
compareControlPositions(std::span<const math::Integer> arguments, const math::Context &context) {
  if (arguments.empty() || (arguments.size() - 1) % 2 != 0) {
    return math::internal_error("A circuit control-set comparison needs two lists of labeled positions");
  }
  const auto count = (arguments.size() - 1) / 2;
  const auto firstCount = arguments.front().as_natural_at_most(count);
  if (!firstCount) {
    return math::internal_error("A circuit control-set comparison needs the number of positions in its first list");
  }
  if (!context.spend_ops(math::SaturatingCount(arguments.size()), "comparing circuit control sets")) {
    return std::nullopt;
  }
  using Key = std::pair<std::uint64_t, std::size_t>;
  llvm::StringMap<std::size_t> positions;
  llvm::SmallVector<Key, 8> controls;
  for (std::size_t index = 1; index < arguments.size(); index += 2) {
    const auto knownLabel = arguments[index].as_natural_at_most(count);
    const auto &bit = arguments[index + 1];
    if (!knownLabel) {
      return math::internal_error("A circuit control-set comparison needs a label for each position");
    }
    const auto found = positions.try_emplace(bit.text(), positions.size()).first;
    controls.emplace_back(*knownLabel, found->second);
  }
  const auto keys = llvm::ArrayRef(controls);
  const auto size = static_cast<std::size_t>(*firstCount);
  const bool equal = sameControlSet(keys.take_front(size), keys.drop_front(size), std::identity{});
  return math::Integer(equal ? 1 : 0);
}

} // namespace

math::XId sameControlSet(math::ExactExprs &x, llvm::ArrayRef<ControlPosition> before,
                         llvm::ArrayRef<ControlPosition> after) {
  const auto key = [](ControlPosition control) { return std::pair(control.label, control.bit.value); };
  if (sameControlSet(before, after, key)) {
    return x.number(math::Rational(1));
  }
  const auto literal = [&](ControlPosition control) { return x.rational(control.bit).has_value(); };
  if (llvm::all_of(before, literal) && llvm::all_of(after, literal)) {
    return x.number(math::Rational(0));
  }
  const auto number = [&](std::size_t value) { return x.number(math::Rational(math::Integer::from_natural(value))); };
  llvm::SmallVector<math::XId, 8> arguments{number(before.size())};
  for (const auto controls : {before, after}) {
    for (const auto &control : controls) {
      arguments.push_back(number(control.label));
      arguments.push_back(control.bit);
    }
  }
  const auto compare = x.function("same_control_set", compareControlPositions);
  return x.call(compare, arguments).value_or(math::XId{});
}

AdjacentReduction reduceAdjacent(math::ExactExprs &x, Kind before, std::optional<math::XId> beforeAngle, Kind after,
                                 std::optional<math::XId> afterAngle) {
  const bool inverseKind =
      before == Kind::andGate ? after == Kind::unand : before != Kind::unand && inverse(before) == after;
  if (!inverseKind || beforeAngle.has_value() != afterAngle.has_value()) {
    return {};
  }
  if (!beforeAngle || x.neg(*beforeAngle) == *afterAngle) {
    return {.action = AdjacentAction::cancel};
  }
  const bool phase = before == Kind::gphase || before == Kind::phase;
  const auto beforeTurns = x.multiple_of_pi(*beforeAngle);
  const auto afterTurns = x.multiple_of_pi(*afterAngle);
  if (!phase && (!beforeTurns || !afterTurns)) {
    return {};
  }
  const auto sum = x.add(*beforeAngle, *afterAngle);
  if (sum == math::XId{}) {
    return {};
  }
  const auto multiple =
      beforeTurns && afterTurns ? std::optional(*beforeTurns + *afterTurns) : x.rotation(sum).pi_multiple;
  if (multiple) {
    const math::Rational period(phase ? 2 : 4);
    const auto residue = *multiple - period * math::Rational(math::floor(*math::divide(*multiple, period)));
    if (residue.is_zero()) {
      return {.action = AdjacentAction::cancel};
    }
    if (phase) {
      return {.action = AdjacentAction::mergePhase, .angle = x.mul(x.number(residue), x.pi())};
    }
  }
  return phase ? AdjacentReduction{.action = AdjacentAction::mergePhase, .angle = sum} : AdjacentReduction{};
}

Gate read(mlir::Operation *op) {
  Gate g{.op = op, .kind = kindOf(op), .targets = {}, .controls = {}, .angle = std::nullopt};
  const llvm::ArrayRef<std::int64_t> bits = op->getAttrOfType<mlir::DenseI64ArrayAttr>("bits").asArrayRef();
  const llvm::ArrayRef<bool> values = op->getAttrOfType<mlir::DenseBoolArrayAttr>("controlValues").asArrayRef();
  const std::size_t targets = op->getNumOperands() - values.size();
  for (std::size_t k = 0; k < op->getNumOperands(); ++k) {
    const Qubit q{.reg = op->getOperand(k), .bit = static_cast<unsigned>(bits[k])};
    if (k < targets) {
      g.targets.push_back(q);
    } else {
      g.controls.push_back(Control{.qubit = q, .value = values[k - targets]});
    }
  }
  if (const auto angle = op->getAttrOfType<AngleAttr>("angle")) {
    g.angle = angle.getId();
  }
  return g;
}

void setControls(Gate &g, llvm::ArrayRef<Control> controls) {
  llvm::SmallVector<mlir::Value> regs;
  llvm::SmallVector<std::int64_t> bits;
  llvm::SmallVector<bool> values;
  for (const Qubit &q : g.targets) {
    regs.push_back(q.reg);
    bits.push_back(q.bit);
  }
  for (const Control &c : controls) {
    regs.push_back(c.qubit.reg);
    bits.push_back(c.qubit.bit);
    values.push_back(c.value);
  }
  mlir::MLIRContext *ctx = g.op->getContext();
  g.op->setOperands(regs);
  g.op->setAttr("bits", mlir::DenseI64ArrayAttr::get(ctx, bits));
  g.op->setAttr("controlValues", mlir::DenseBoolArrayAttr::get(ctx, values));
  g.controls.assign(controls.begin(), controls.end());
}

std::vector<Qubit> qubitsOf(mlir::Value reg) { return CircuitBuilder::qubits(reg); }

bool sameTargets(const Gate &before, const Gate &after) {
  if (before.targets == after.targets) {
    return true;
  }
  return before.kind == Kind::swap && after.kind == Kind::swap && before.targets.front() == after.targets.back() &&
         before.targets.back() == after.targets.front();
}

Key keyOf(Kind kind, const Gate &g, std::optional<Control> skip) {
  const auto word = [](mlir::Value v) { return reinterpret_cast<std::uintptr_t>(v.getAsOpaquePointer()); };
  Key out{static_cast<std::uintptr_t>(kind), g.targets.size()};
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> targets;
  for (const Qubit &q : g.targets) {
    targets.emplace_back(word(q.reg), q.bit);
  }
  if (kind == Kind::swap) {
    marble::sort(targets); // a SWAP's two targets are a set
  }
  std::vector<std::array<std::uintptr_t, 3>> controls;
  for (const Control &c : g.controls) {
    if (!skip || c != *skip) {
      controls.push_back({word(c.qubit.reg), c.qubit.bit, c.value ? 1U : 0U});
    }
  }
  marble::sort(controls);
  for (const auto &[w, b] : targets) {
    out.insert(out.end(), {w, b});
  }
  for (const auto &c : controls) {
    out.insert(out.end(), c.begin(), c.end());
  }
  if (skip) {
    out.insert(out.end(), {word(skip->qubit.reg), skip->qubit.bit, skip->value ? 1U : 0U});
  }
  return out;
}

} // namespace marble::circuit::passes
