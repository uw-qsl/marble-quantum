#include "marble/Circuit/Builder.h"

#include "PassGates.h"

#include <algorithm>
#include <ranges>
#include <utility>

#include "llvm/Support/raw_ostream.h"
#include <format>

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Context.h"

namespace marble::circuit {

// The circuit goes at the caller's insertion point, but gates go through a builder of its own inside the body,
// so the caller's insertion point stays after the circuit and the next circuit lands beside this one, not inside it.
CircuitBuilder::CircuitBuilder(mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name)
    : builder_(builder.getContext()), loc_(loc) {
  circuit_ = CircuitOp::create(builder, loc, builder.getStringAttr(name));
  builder_.setInsertionPointToStart(&circuit_.getBody().emplaceBlock());
}

math::ExactExprs &CircuitBuilder::exact() const { return MarbleDialect::of(builder_.getContext()).exact(); }

bool CircuitBuilder::chargeOperation(std::size_t operands) {
  if (work_ == nullptr) {
    return true;
  }
  // Each operation constructs an MLIR instruction and stores its register references and bit attributes.
  // Counting and circuit passes also visit this instruction and its operands.
  constexpr std::uint64_t kInstructionOps = 32;
  const auto operations = math::SaturatingCount(kInstructionOps) + operands;
  visitWork_ = visitWork_ + operations;
  return work_->spend_ops(operations, "building circuit instructions").has_value();
}

void CircuitBuilder::reject(math::Error error) {
  if (!failure_) {
    failure_ = std::move(error);
  }
}

mlir::Value CircuitBuilder::input(unsigned width) {
  static_cast<void>(chargeOperation(width));
  remainingGates_.clear();
  return InputOp::create(builder_, loc_, RegisterType::get(builder_.getContext(), width));
}
mlir::Value CircuitBuilder::alloc(unsigned width) {
  static_cast<void>(chargeOperation(width));
  kept_ += width;
  remainingGates_.clear();
  return AllocOp::create(builder_, loc_, RegisterType::get(builder_.getContext(), width), false);
}
mlir::Value CircuitBuilder::temporary(unsigned width) {
  static_cast<void>(chargeOperation(width));
  remainingGates_.clear();
  return AllocOp::create(builder_, loc_, RegisterType::get(builder_.getContext(), width), true);
}
void CircuitBuilder::free(mlir::Value reg) {
  if (projected_.contains(reg)) {
    reject(math::internal_error("A postselected register must stay held until output").error());
    return;
  }
  if (chargeOperation(1)) {
    remainingGates_.clear();
    FreeOp::create(builder_, loc_, reg);
  }
}
void CircuitBuilder::output(llvm::ArrayRef<Qubit> qubits) {
  if (llvm::any_of(qubits, [&](Qubit qubit) { return projected_.contains(qubit.reg); })) {
    reject(math::internal_error("The data output must be disjoint from postselected registers").error());
    return;
  }
  if (!chargeOperation(qubits.size())) {
    return;
  }
  llvm::SmallVector<mlir::Value> regs;
  llvm::SmallVector<std::int64_t> bits;
  for (const Qubit &q : qubits) {
    regs.push_back(q.reg);
    bits.push_back(q.bit);
  }
  remainingGates_.clear();
  OutputOp::create(builder_, loc_, regs, builder_.getDenseI64ArrayAttr(bits));
}
void CircuitBuilder::postselect(mlir::Value reg) {
  if (auto alloc = reg.getDefiningOp<AllocOp>(); alloc && alloc.getTemporary()) {
    reject(math::internal_error("A postselected register must stay held until output").error());
    return;
  }
  if (chargeOperation(1)) {
    projected_.insert(reg);
    remainingGates_.clear();
    PostselectOp::create(builder_, loc_, reg);
  }
}

std::vector<Qubit> CircuitBuilder::qubits(mlir::Value reg) {
  std::vector<Qubit> out;
  for (unsigned k = 0; k < mlir::cast<RegisterType>(reg.getType()).getWidth(); ++k) {
    out.push_back(Qubit{.reg = reg, .bit = k});
  }
  return out;
}

void CircuitBuilder::discardInversePairs() {
  for (const auto &[gate, angle] : mergedPhases_) {
    gate->setAttr("angle", AngleAttr::get(gate->getContext(), angle));
  }
  mergedPhases_.clear();
  for (mlir::Operation *gate : inversePairs_) {
    gate->erase();
  }
  inversePairs_.clear();
  remainingGates_.clear();
  retainInversePairs_ = false;
}

void CircuitBuilder::cancelWithPrevious(mlir::Operation &gate) {
  mlir::Operation *previous =
      retainInversePairs_ ? (remainingGates_.empty() ? nullptr : remainingGates_.back()) : gate.getPrevNode();
  if (previous && passes::isGate(previous)) {
    const auto before = passes::read(previous);
    const auto after = passes::read(&gate);
    const auto key = [](const Control &control) {
      return std::pair(passes::keyOf(control.qubit), static_cast<unsigned>(control.value));
    };
    if (passes::sameTargets(before, after) &&
        passes::sameControlSet(llvm::ArrayRef(before.controls), llvm::ArrayRef(after.controls), key)) {
      const auto merged = mergedPhases_.find(previous);
      const auto beforeAngle = merged == mergedPhases_.end() ? before.angle : std::optional(merged->second);
      const auto reduction = passes::reduceAdjacent(exact(), before.kind, beforeAngle, after.kind, after.angle);
      if (reduction.action == passes::AdjacentAction::cancel) {
        if (retainInversePairs_) {
          remainingGates_.pop_back();
          mergedPhases_.erase(previous);
          inversePairs_.push_back(previous);
          inversePairs_.push_back(&gate);
        } else {
          gate.erase();
          previous->erase();
        }
        return;
      }
      if (reduction.action == passes::AdjacentAction::mergePhase) {
        if (retainInversePairs_) {
          mergedPhases_.insert_or_assign(previous, reduction.angle);
          inversePairs_.push_back(&gate);
        } else {
          previous->setAttr("angle", AngleAttr::get(previous->getContext(), reduction.angle));
          gate.erase();
        }
        return;
      }
    }
  }
  if (retainInversePairs_) {
    remainingGates_.push_back(&gate);
  }
}

namespace {

auto controlKey(const Control &control) {
  return std::pair(passes::keyOf(control.qubit), static_cast<unsigned>(control.value));
}

auto conjunction(llvm::ArrayRef<Control> first, llvm::ArrayRef<Control> second) {
  return passes::controlConjunction(
      first, second, [](const Control &c) { return passes::keyOf(c.qubit); }, [](const Control &c) { return c.value; });
}

} // namespace

template <class Gate>
void CircuitBuilder::gate(llvm::ArrayRef<Qubit> targets, llvm::ArrayRef<Control> own, std::optional<math::XId> angle) {
  const auto controlCount = inForce_.size() + own.size();
  if (!chargeOperation(targets.size() + controlCount)) {
    return;
  }
  llvm::SmallVector<mlir::Value> regs;
  llvm::SmallVector<std::int64_t> bits;
  llvm::SmallVector<bool> values;
  for (const Qubit &q : targets) {
    regs.push_back(q.reg);
    bits.push_back(q.bit);
  }
  const auto controls = conjunction(inForce_, own);
  if (!controls) {
    return;
  }
  for (const Control &control : *controls) {
    regs.push_back(control.qubit.reg);
    bits.push_back(control.qubit.bit);
    values.push_back(control.value);
  }
  mlir::MLIRContext *ctx = builder_.getContext();
  auto written =
      Gate::create(builder_, loc_, regs, builder_.getDenseI64ArrayAttr(bits), builder_.getDenseBoolArrayAttr(values),
                   angle.has_value() ? AngleAttr::get(ctx, *angle) : AngleAttr());
  if (!projected_.empty() &&
      llvm::any_of(basisChangingTargets(written), [&](Qubit qubit) { return projected_.contains(qubit.reg); })) {
    written.erase();
    reject(math::internal_error("A gate changes a postselected register after its projection").error());
    return;
  }
  cancelWithPrevious(*written.getOperation());
}

void CircuitBuilder::x(Qubit q, llvm::ArrayRef<Control> own) { gate<XOp>({q}, own, std::nullopt); }
void CircuitBuilder::z(Qubit q, llvm::ArrayRef<Control> own) { gate<ZOp>({q}, own, std::nullopt); }
void CircuitBuilder::h(Qubit q, llvm::ArrayRef<Control> own) { gate<HOp>({q}, own, std::nullopt); }
void CircuitBuilder::s(Qubit q, llvm::ArrayRef<Control> own) { gate<SOp>({q}, own, std::nullopt); }
void CircuitBuilder::sdg(Qubit q, llvm::ArrayRef<Control> own) { gate<SdgOp>({q}, own, std::nullopt); }
void CircuitBuilder::swap(Qubit a, Qubit b, llvm::ArrayRef<Control> own) { gate<SwapOp>({a, b}, own, std::nullopt); }
void CircuitBuilder::ry(Qubit q, math::XId angle, llvm::ArrayRef<Control> own) { gate<RyOp>({q}, own, angle); }
void CircuitBuilder::rz(Qubit q, math::XId angle, llvm::ArrayRef<Control> own) { gate<RzOp>({q}, own, angle); }
void CircuitBuilder::phase(Qubit q, math::XId angle, llvm::ArrayRef<Control> own) { gate<PhaseOp>({q}, own, angle); }
void CircuitBuilder::gphase(math::XId angle, llvm::ArrayRef<Control> own) { gate<GPhaseOp>({}, own, angle); }

// target ← a ∧ b ∧ (every control in force). An AND takes exactly two controls, so k ≥ 1 controls in force are first
// folded into one, p, by a ladder of k − 1 ANDs, and target ← (a ∧ b) ∧ p: one more AND per control. The ladder is
// recorded so that unand can undo exactly it.
void CircuitBuilder::andGate(Qubit target, Control a, Control b) {
  auto saved = std::exchange(inForce_, {});
  const auto inputs = conjunction({a, b}, saved);
  Computed record{.target = target, .a = a, .b = b, .outer = {}, .ladder = {}, .predicate = inputs};
  if (!inputs || inputs->size() == 1) {
    if (inputs) {
      x(target, *inputs);
    }
    inForce_ = std::move(saved);
    computed_.push_back(std::move(record));
    return;
  }
  record.a = (*inputs)[0];
  record.b = (*inputs)[1];
  record.outer.assign(inputs->begin() + 2, inputs->end());

  if (record.outer.empty()) {
    gate<AndOp>({target}, {record.a, record.b}, std::nullopt);
  } else {
    const auto fresh = [&](Control x, Control y) {
      const mlir::Value reg = temporary(1);
      const Qubit t{.reg = reg, .bit = 0};
      gate<AndOp>({t}, {x, y}, std::nullopt);
      record.ladder.emplace_back(t, reg);
      return Control{.qubit = t, .value = true};
    };
    Control p = record.outer[0];
    for (std::size_t k = 1; k < record.outer.size(); ++k) {
      p = fresh(p, record.outer[k]);
    }
    const Control u = fresh(record.a, record.b);
    gate<AndOp>({target}, {u, p}, std::nullopt);
  }
  inForce_ = std::move(saved);
  computed_.push_back(std::move(record));
}

// Uncomputes the latest AND into `target` by replaying its ladder in reverse. That is correct only when its own two
// controls and those in force match the ones it was computed under, so the builder rejects a mismatch before replay.
void CircuitBuilder::unand(Qubit target, Control a, Control b) {
  const auto found =
      std::ranges::find_if(std::views::reverse(computed_), [&](const Computed &c) { return c.target == target; });
  if (found == computed_.rend()) {
    reject(math::internal_error("Uncomputing an AND needs 1 matching computation for the target, found 0").error());
    return;
  }
  const auto inputs = conjunction({a, b}, inForce_);
  if (found->predicate.has_value() != inputs.has_value() ||
      (inputs && !passes::sameControlSet(llvm::ArrayRef(*found->predicate), llvm::ArrayRef(*inputs), controlKey))) {
    const auto describe = [](Control first, Control second, llvm::ArrayRef<Control> outer) {
      std::string result;
      llvm::raw_string_ostream out(result);
      const auto write = [&](Control c) {
        out << " (" << c.qubit.reg << ", bit " << c.qubit.bit << ", " << c.value << ")";
      };
      write(first);
      write(second);
      for (const Control c : outer) {
        write(c);
      }
      return result;
    };
    reject(math::internal_error(std::format("AND controls computed with{}, uncomputed with{}",
                                            describe(found->a, found->b, found->outer), describe(a, b, inForce_)))
               .error());
    return;
  }
  const Computed record = std::move(*found);
  computed_.erase(std::next(found).base());
  if (!record.predicate) {
    return;
  }
  const CircuitBuilder::Uncontrolled uncontrolled(*this);
  if (record.predicate->size() == 1) {
    x(target, *record.predicate);
    return;
  }
  if (record.outer.empty()) {
    gate<UnandOp>({target}, {record.a, record.b}, std::nullopt);
    return;
  }
  const std::vector<std::pair<Qubit, mlir::Value>> &ladder = record.ladder;
  // The ladder's last temporary holds u = a ∧ b; p is the one before it, or the single control in force.
  const Control u{.qubit = ladder.back().first, .value = true};
  const Control p =
      ladder.size() >= 2 ? Control{.qubit = ladder[ladder.size() - 2].first, .value = true} : record.outer[0];
  gate<UnandOp>({target}, {u, p}, std::nullopt);
  for (std::size_t k = ladder.size(); k-- > 0;) {
    const Qubit t = ladder[k].first;
    if (k + 1 == ladder.size()) { // u = a ∧ b
      gate<UnandOp>({t}, {record.a, record.b}, std::nullopt);
    } else { // the prefix: t_k = t_{k−1} ∧ c_{k+1}, t_0 = c_0 ∧ c_1
      const Control prev = k == 0 ? record.outer[0] : Control{.qubit = ladder[k - 1].first, .value = true};
      gate<UnandOp>({t}, {prev, record.outer[k + 1]}, std::nullopt);
    }
    free(ladder[k].second);
  }
}

CircuitBuilder::Controlled::Controlled(CircuitBuilder &builder, llvm::ArrayRef<Control> controls)
    : builder_(builder), saved_(builder.inForce_.size()) {
  builder.inForce_.insert(builder.inForce_.end(), controls.begin(), controls.end());
}
CircuitBuilder::Controlled::~Controlled() { builder_.inForce_.resize(saved_); }

CircuitBuilder::Uncontrolled::Uncontrolled(CircuitBuilder &builder)
    : builder_(builder), saved_(std::exchange(builder.inForce_, {})) {}
CircuitBuilder::Uncontrolled::~Uncontrolled() { builder_.inForce_ = std::move(saved_); }

CircuitBuilder::Without::Without(CircuitBuilder &builder, llvm::ArrayRef<Control> controls)
    : builder_(builder), saved_(builder.inForce_) {
  std::erase_if(builder.inForce_, [&](const Control &c) { return llvm::is_contained(controls, c); });
}
CircuitBuilder::Without::~Without() { builder_.inForce_ = std::move(saved_); }

} // namespace marble::circuit
