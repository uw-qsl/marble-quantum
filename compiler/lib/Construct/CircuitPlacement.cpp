#include "Construct/CircuitPlacement.h"

#include <format>

#include "Circuit/PassGates.h"
#include "Construct/Registers.h"
#include "Normalize/Declarations/Matching.h"
#include "Select/Combinators.h"
#include "Support/PowerOfTwo.h"
#include "marble/math/Rewrite.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::declaration {
Circuit::Circuit(Scope &scope, math::ExactExprs &exact, math::XId width, bool transpose, bool commonCoordinateLayout)
    : scope_(&scope), type_(scope.type()), exact_(exact),
      inventory_{.width = width, .ancillas = integer(0), .temporaries = integer(0)}, transpose_(transpose),
      sharedCoordinates_(commonCoordinateLayout || type_.getRows() == type_.getCols()) {
  const MatrixType type = type_;
  const auto columns = scope_->answer(select::widthOf(exact_, scope_->queries, type.getCols()));
  const auto rows = scope_->answer(select::widthOf(exact_, scope_->queries, type.getRows()));
  registers_.push_back({.width = columns.value_or(width)});
  registers_.push_back({.width = rows.value_or(width)});
  loopBounds_.push_back({.bound = {}});
  sequenceNodes_.push_back({.mayBeEmpty = true, .lifetimeOnly = true});
  beginSequenceFrame();
}

Circuit::Circuit(MatrixType type, LowerContext &lower, llvm::ArrayRef<circuit::Qubit> in,
                 llvm::ArrayRef<circuit::Qubit> out, bool transpose, bool sharedCoordinates)
    : scope_(nullptr), type_(type), exact_(lower.exact), lower_(&lower), inventory_{}, transpose_(transpose),
      sharedCoordinates_(sharedCoordinates) {
  registers_.push_back({.qubits = llvm::to_vector(in), .concreteWidth = static_cast<unsigned>(in.size())});
  registers_.push_back({.qubits = llvm::to_vector(out), .concreteWidth = static_cast<unsigned>(out.size())});
  sequenceNodes_.push_back({.mayBeEmpty = true, .lifetimeOnly = true});
}

// A check that fails after the meter in force refused is the stop's and no fault (MatchContext::reportInternalError):
// the refusal is then what the circuit is rejected with, so that it is declined or reported as any refusal is.
void Circuit::reject(std::string_view reason) {
  failed_ = true;
  const std::optional<math::Error> &stopped = exact_.context().meter_refusal();
  const math::Error error = stopped ? *stopped : math::internal_error(reason).error();
  if (lower_) {
    lower_->builder.reject(error);
  } else {
    scope_->failed = true;
    (void)marble::reportInternalError(scope_->queries.terms().here(), "counting a construction", error);
  }
}

unsigned Circuit::coordinateRegister(Axis axis) const { return axis == Axis::column || sharedCoordinates_ ? 0 : 1; }

Formula Circuit::indexValue(const math::Integer &value, std::size_t loop) {
  normalize::Build build(scope_->queries);
  math::Formula written{.op = math::FormulaOp::integer, .number = math::Rational(value)};
  if (loop != 0) {
    auto &name = loopBounds_[loop].variable;
    if (name.empty()) {
      name = build.fresh("repeat");
      indicesInScope_.try_emplace(name, loop);
    }
    written = {.op = math::FormulaOp::variable, .name = name};
  }
  const auto index = scope_->answer(build.formula(std::move(written)));
  return index ? readFormula(*scope_, *index) : Formula();
}

std::size_t Circuit::beginRepeat(math::XId count, math::XId first, std::optional<unsigned> registerId) {
  const auto id = loopBounds_.size();
  loopBounds_.push_back({.bound = count, .first = first, .fullRegister = registerId});
  repeats_.push_back(id);
  beginSequenceFrame();
  return id;
}

void Circuit::endRepeat() {
  const auto id = repeats_.pop_back_val();
  indicesInScope_.erase(loopBounds_[id].variable);
  endSequenceRepeat(id);
}

math::XId Circuit::scalar(const Formula &formula) {
  bool missingRange = false;
  const auto value = valueOf(*scope_, formula, &missingRange);
  if (missingRange && scope_->undecidedConstructionReason) {
    FormulaCondition::noteMissingRange();
    return integer(0);
  }
  if (!value) {
    reject("A construction formula must have a value after matching");
    return integer(0);
  }
  return scalar(*value);
}

math::XId Circuit::scalar(math::ExprId value) {
  auto &formulas = scope_->queries.formulas();
  if (!math::reads_free(formulas, value)) {
    return exact_.scalar(value);
  }

  normalize::Build build(scope_->queries);
  llvm::SmallVector<math::Substitution, 2> bindings;
  for (auto &name : math::free_variables(formulas, value)) {
    const auto found = indicesInScope_.find(name);
    if (found == indicesInScope_.end()) {
      reject("A construction formula reads an index outside its recorded range");
      return integer(0);
    }
    const auto param = scope_->answer(build.formula(math::Formula{.op = math::FormulaOp::param, .name = name}));
    if (!param) {
      return integer(0);
    }
    loopBounds_[found->second].usesIndex = true;
    bindings.push_back({.name = std::move(name), .image = *param});
  }
  const auto bound =
      scope_->answer(scope_->queries.answered(math::substitute(formulas, value, bindings, exact_.context().budget())));
  needsBindings_ = true;
  return bound ? exact_.scalar(*bound) : integer(0);
}

mlir::FailureOr<math::Integer> Circuit::planCountAt(math::XId value, llvm::StringRef purpose) {
  if (!bindings_) {
    return countAt(*lower_, value, purpose);
  }
  const auto result = exact_.count(value, *bindings_);
  if (!result) {
    return lower_->declineOrReportFault("lowering a circuit value", std::format("cannot lower {}", purpose.str()),
                                        result.error());
  }
  return *result;
}

mlir::FailureOr<std::uint64_t> Circuit::planIndexAt(math::XId value, llvm::StringRef purpose) {
  const auto result = planCountAt(value, purpose);
  return mlir::failed(result) ? mlir::FailureOr<std::uint64_t>(mlir::failure()) : indexOf(*lower_, *result, purpose);
}

mlir::FailureOr<math::XId> Circuit::planValueAt(math::XId value, llvm::StringRef purpose) {
  if (!bindings_) {
    return valueAt(*lower_, value, purpose);
  }
  const auto result = exact_.at(value, *bindings_);
  if (!result) {
    return lower_->declineOrReportFault("lowering a circuit value", std::format("cannot lower {}", purpose.str()),
                                        result.error());
  }
  return *result;
}

void Circuit::bindPosition(std::size_t loop, std::optional<math::Integer> position) {
  const auto &name = boundNames_[loop];
  if (!name.empty()) {
    if (position) {
      bindings_->params.insert_or_assign(name, *position);
    } else {
      bindings_->params.erase(name);
    }
  }
  boundPositions_[loop] = std::move(position);
}

unsigned Circuit::writtenWidth(math::XId width) {
  const auto value = planCountAt(width, "a construction register");
  if (mlir::failed(value)) {
    failed_ = true;
    return 0;
  }
  const auto bits = registerWidthIfRepresentable(lower_->builder, *value);
  if (mlir::failed(bits) || *bits == 0) {
    return 0;
  }
  if (!lower_->queries.context().fits_ops(math::SaturatingCount(*bits), "sizing a construction register")) {
    failed_ = true;
    return 0;
  }
  return *bits;
}

void Circuit::allocateWritten(Register &reg) {
  const auto bits = reg.concreteWidth;
  reg.allocated = reg.temporary ? lower_->builder.temporary(bits) : lower_->builder.alloc(bits);
  reg.qubits = llvm::to_vector(circuit::CircuitBuilder::qubits(reg.allocated));
}

void Circuit::writeLifetime(RegisterLifetime lifetime) {
  auto &reg = registers_[lifetime.registerId];
  if (lifetime.opens) {
    if (reg.concreteWidth == 0 || bindings_) {
      reg.concreteWidth = writtenWidth(reg.width);
    }
    if (reg.temporary) {
      reg.priorAllocations.push_back(reg.allocated);
    }
    if (reg.concreteWidth != 0) {
      allocateWritten(reg);
    } else {
      reg.allocated = {};
      reg.qubits.clear();
    }
  } else {
    if (reg.allocated) {
      lower_->builder.free(reg.allocated);
    }
    reg.allocated = reg.priorAllocations.pop_back_val();
    reg.qubits = reg.allocated ? llvm::to_vector(circuit::CircuitBuilder::qubits(reg.allocated))
                               : llvm::SmallVector<circuit::Qubit>();
  }
}

Circuit::SequenceView Circuit::recordLifetime(RegisterLifetime lifetime) {
  const auto presence = exact_.positive(registers_[lifetime.registerId].width);
  if (presence == integer(0)) {
    return {};
  }
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = lifetime,
                            .mayBeEmpty = true,
                            .reversible = false,
                            .lifetimeOnly = true,
                            .barrierPresent = presence});
  return view;
}

void Circuit::trackLifetime(RegisterLifetime lifetime) { appendSequence(recordLifetime(lifetime)); }

unsigned Circuit::allocate(math::XId width, bool temporary) {
  const auto id = static_cast<unsigned>(registers_.size());
  registers_.push_back({.width = width, .temporary = temporary});
  trackLifetime({.registerId = id, .opens = true});
  return id;
}

circuit::Qubit Circuit::written(Qubit qubit) {
  const auto &qubits = registers_[qubit.register_].qubits;
  if (qubit.sliceWidth_ != math::XId{}) {
    const auto selected = planCountAt(qubit.sliceWidth_, "a construction qubit slice’s length");
    const auto relative = planCountAt(qubit.indexInSlice_, "a construction qubit’s position in its slice");
    if (mlir::failed(selected) || mlir::failed(relative)) {
      failed_ = true;
      return {};
    }
    if (relative->sign() < 0 || *relative >= *selected) {
      reject("A qubit position must be inside the selected qubits");
      return {};
    }
  }
  auto position = qubit.position_;
  if (qubit.positionInRepeat_ != math::XId{}) {
    const auto bound = planIndexAt(qubit.positionInRepeat_, "a construction qubit’s position");
    if (mlir::failed(bound)) {
      failed_ = true;
      return {};
    }
    position = *bound;
  } else if (qubit.loop_ != 0) {
    const auto &bound = boundPositions_[qubit.loop_];
    if (!bound) {
      reject("A construction gate needs a bound qubit position");
      return {};
    }
    const auto placed = indexOf(*lower_, *bound, "a construction qubit’s position");
    if (mlir::failed(placed)) {
      failed_ = true;
      return {};
    }
    position = *placed;
  }
  if (position >= qubits.size()) {
    reject("A construction gate needs a qubit in its register");
    return {};
  }
  return qubits[position];
}

math::XId Circuit::positionOf(Qubit wire) {
  return wire.positionInRepeat_ != math::XId{}
             ? wire.positionInRepeat_
             : exact_.number(math::Rational(math::Integer::from_natural(wire.position_)));
}

std::optional<math::XId> Circuit::constantPositionDifference(Qubit left, Qubit right) {
  // A whole-register iterator can carry its position implicitly.
  const auto implicit = [](Qubit wire) { return wire.loop_ != 0 && wire.positionInRepeat_ == math::XId{}; };
  if (implicit(left) || implicit(right))
    return std::nullopt;
  const auto difference = exact_.sub(positionOf(left), positionOf(right));
  return exact_.rational(difference) ? std::optional(difference) : std::nullopt;
}

std::optional<llvm::SmallVector<QubitEquals, 4>> Circuit::effectiveControls() {
  auto normalized = circuit::passes::controlConjunction(llvm::ArrayRef(controls_), {}, wireKey,
                                                        [](const QubitEquals &control) { return control.value == 1; });
  if (!normalized || normalized->size() < 2)
    return normalized;

  llvm::SmallDenseMap<unsigned, llvm::SmallVector<Qubit, 2>, 4> byRegister;
  for (const auto &control : *normalized) {
    const auto &wire = control.qubit;
    byRegister[wire.register_ < 2 ? 0 : wire.register_].push_back(wire);
  }
  for (const auto &[registerId, wires] : byRegister) {
    if (wires.size() < 2)
      continue;
    const auto first = wires.front();
    if (registerId == 0 && llvm::any_of(wires, [&](Qubit wire) { return wire.register_ != first.register_; })) {
      // The layout may reuse input wires as output wires.
      needsBindings_ = true;
      continue;
    }
    if (llvm::none_of(wires, varies))
      continue;
    // Distinct constant offsets from one position remain distinct at every trip.
    llvm::SmallDenseSet<unsigned, 4> offsets{integer(0).value};
    for (const auto wire : llvm::ArrayRef(wires).drop_front()) {
      const auto offset = constantPositionDifference(wire, first);
      if (!offset || !offsets.insert(offset->value).second) {
        needsBindings_ = true;
        break;
      }
    }
  }
  return normalized;
}

std::expected<select::Inventory, std::string_view> Circuit::count() {
  if (needsBindings_) {
    return std::unexpected("a repeat binds gate values or wire aliases");
  }
  const auto root = finishRecording();
  countStorage(root);
  if (!countSequences()) {
    return std::unexpected(needsBindings_ ? "a projection needs placed wire aliases" : "phase presence is undecided");
  }
  return std::move(inventory_);
}

Circuit::SequenceView Circuit::finishRecording() {
  if (!root_) {
    root_ = reduceLocalControls(endSequenceFrame());
    root_->reversed = root_->reversed != transpose_;
    reuseProjectionSources(*root_);
  }
  return *root_;
}

mlir::FailureOr<bool> Circuit::hasUnitaryBlock() {
  if (type_.getRows() != type_.getCols() || registers_.size() != 2)
    return false;
  llvm::SmallVector<std::size_t> pending{finishRecording().node};
  llvm::SmallDenseSet<std::size_t, 8> seen;
  while (!pending.empty()) {
    const auto index = pending.pop_back_val();
    if (index == 0 || !seen.insert(index).second)
      continue;
    const auto &contents = sequenceNodes_[index].contents;
    if (const auto *gate = std::get_if<Instruction>(&contents)) {
      if (gate->gate == Gate::computeAnd || gate->gate == Gate::uncomputeAnd)
        return false;
    } else if (const auto *parts = std::get_if<SequenceParts>(&contents)) {
      for (const auto part : parts->parts)
        pending.push_back(part.node);
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&contents)) {
      pending.push_back(repeat->body.node);
    } else if (const auto *choice = std::get_if<SequenceChoice>(&contents)) {
      pending.push_back(choice->yes.node);
      pending.push_back(choice->no.node);
    } else if (const auto *placement = std::get_if<SequencePlacement>(&contents)) {
      pending.push_back(placement->view.node);
    } else {
      return false;
    }
  }
  auto &queries = scope_->queries;
  const auto extents = queries.extents(type_.getRows());
  if (mlir::failed(extents))
    return mlir::failure();
  return llvm::all_of(*extents, [&](math::PolyId extent) {
    const auto exponent = compiler::exponentOfTwo(queries.context(), extent);
    if (!exponent)
      return false;
    const auto *polynomial = std::get_if<math::PolyId>(&*exponent);
    return !polynomial || queries.context().is_integral(*polynomial);
  });
}

Circuit::Plan Circuit::takePlan() && {
  Plan plan;
  plan.type_ = type_;
  plan.root_ = finishRecording();
  plan.transpose_ = transpose_;
  plan.sharedCoordinates_ = sharedCoordinates_;
  plan.nodes_ = std::move(sequenceNodes_);
  plan.registers_ = std::move(registers_);
  for (auto &loop : loopBounds_) {
    plan.boundNames_.push_back(loop.usesIndex ? std::move(loop.variable) : std::string());
  }
  return plan;
}

mlir::LogicalResult Circuit::write(const Plan &plan, LowerContext &lower, llvm::ArrayRef<circuit::Qubit> in,
                                   llvm::ArrayRef<circuit::Qubit> out) {
  const bool exchanged = plan.transpose_ && !plan.sharesCoordinateRegister();
  Circuit writer(plan.type_, lower, exchanged ? out : in, exchanged ? in : out, plan.transpose_,
                 plan.sharesCoordinateRegister());
  writer.boundNames_ = plan.boundNames_;
  writer.boundPositions_.resize(plan.boundNames_.size());
  if (llvm::any_of(plan.boundNames_, [](const std::string &name) { return !name.empty(); })) {
    writer.bindings_.emplace(lower.names);
  }
  for (const auto &reg : llvm::ArrayRef(plan.registers_).drop_front(2)) {
    writer.registers_.push_back({.width = reg.width, .temporary = reg.temporary});
  }
  writer.writeSequence(plan.nodes_, plan.root_);
  return mlir::success(!writer.failed() && !lower.exact.context().meter_refused());
}

} // namespace marble::construct::declaration
