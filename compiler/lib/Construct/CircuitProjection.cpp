#include "Construct/CircuitPlacement.h"

#include "Circuit/ComparisonBits.h"
#include "Circuit/PassGates.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Predicate.h"
#include "marble/Transforms/Faults.h"

namespace marble::construct::declaration {

void Circuit::postselect(const RangeCondition &condition) {
  const auto &coordinate = FrameworkAccess::expression(condition.value);
  if (!coordinate || coordinate->form != Form::coordinate || !coordinate->side || coordinate->axisComponent) {
    reject("Range postselection needs a circuit coordinate");
    return;
  }
  const Axis axis = *coordinate->side;
  const auto type = type_;
  const auto shape = axis == Axis::row ? type.getRows() : type.getCols();
  if (condition.index) {
    const auto &bound = condition.index->matched().index;
    if (!bound && scope_->undecidedConstructionReason) {
      FormulaCondition::noteMissingRange();
      return;
    }
    if (!bound || bound->shape.getSizes().size() != 1 || shape.getSizes().size() != 1) {
      reject("Interval postselection needs one axis and a bound range");
      return;
    }
    const auto low = bound->lower ? scalar(readFormula(*scope_, *bound->lower)) : integer(0);
    project(IntervalProjection{.axis = axis,
                               .low = low,
                               .high = exact_.add(low, scalar(readFormula(*scope_, bound->shape.getSizes().front())))});
    return;
  }

  const auto &start = FrameworkAccess::expression(condition.low);
  const auto &limit = FrameworkAccess::expression(condition.high);
  if (start->literal == 0 && limit->form == Form::rangeSize && limit->declaredRange && !limit->declaredRange->low &&
      limit->declaredRange->side == axis) {
    project(FullRangeProjection{.axis = axis, .shape = shape});
    return;
  }
  if (shape.getSizes().size() != 1) {
    reject("Interval postselection needs a one-axis coordinate");
    return;
  }
  project(IntervalProjection{.axis = axis, .low = scalar(condition.low), .high = scalar(condition.high)});
}

void Circuit::project(ProjectionTest accept) {
  const auto controls = effectiveControls();
  if (!controls)
    return;
  if (const auto *condition = std::get_if<QubitEquals>(&accept);
      condition && (condition->qubit.circuit_ != this || (condition->value != 0 && condition->value != 1))) {
    reject("Bit postselection needs a circuit qubit compared with zero or one");
    return;
  }
  if (auto *full = std::get_if<FullRangeProjection>(&accept)) {
    // Square sums already vanish on their input padding. Their branch controls
    // can be omitted only while testing the untouched input (Inventory.h).
    full->checksUntouchedInput =
        !inputMayHaveChanged_ && coordinateRegister(full->axis) == 0 && controls->empty() && outsideControls_;
  }
  Projection projection{.accept = accept, .controls = *controls, .inheritsControls = outsideControls_};
  if (const auto *bit = std::get_if<QubitEquals>(&projection.accept)) {
    for (const auto &control : projection.controls) {
      const auto &source = bit->qubit;
      const auto &enable = control.qubit;
      if (source.register_ != enable.register_) {
        projection.priceNeedsPlacement |= source.register_ < 2 && enable.register_ < 2;
      } else if (wireKey(*bit) != wireKey(control) && (varies(source) || varies(enable))) {
        const auto difference = constantPositionDifference(source, enable);
        if (difference && *difference != integer(0))
          continue;
        if (projection.alias || source.loop_ == enable.loop_ || source.positionInRepeat_ != math::XId{} ||
            enable.positionInRepeat_ != math::XId{} || (source.loop_ != 0 && enable.loop_ != 0)) {
          projection.priceNeedsPlacement = true;
        } else {
          const auto &varying = source.loop_ == 0 ? enable : source;
          const auto &fixed = source.loop_ == 0 ? source : enable;
          projection.alias = ProjectionAlias{.loop = varying.loop_, .position = fixed.position_};
        }
      }
    }
  } else if (const auto *interval = std::get_if<IntervalProjection>(&projection.accept)) {
    const auto reg = coordinateRegister(interval->axis);
    projection.priceNeedsPlacement = llvm::any_of(projection.controls, [&](const QubitEquals &control) {
      const auto &wire = control.qubit;
      return wire.register_ < 2 && (wire.register_ != reg || varies(wire));
    });
  }
  appendSequence(recordProjection(std::move(projection)));
}

void Circuit::rejectUnderControls() {
  if (controlSlices_.empty()) {
    project(RejectAll{});
    return;
  }
  if (!effectiveControls())
    return;
  // Write the predicate into a fresh kept flag. Its projection is unconditional:
  // where any control is disabled the flag stays zero.
  const auto flag = Qubit(*this, allocate(integer(1), false), 0);
  emit(Gate::x, flag);
  const auto view = recordProjection({.accept = flag == 0, .inheritsControls = false});
  if (auto *projection = std::get_if<Projection>(&sequenceNodes_[view.node].contents)) {
    projection->reusesSource = true;
    projection->kept = integer(0);
  }
  appendSequence(view);
}

Circuit::SequenceView Circuit::recordProjection(Projection projection) {
  const auto zero = integer(0);
  const auto one = integer(1);
  projection.kept = zero;
  projection.scratch = zero;
  const auto compare = [&](ProjectionComparison comparison) {
    projection.kept = exact_.add(projection.kept, exact_.add(comparison.compares, comparison.rejects));
    const auto bits = circuit::comparisonBits(exact_, comparison.width, comparison.threshold);
    projection.scratch =
        exact_.max(projection.scratch, exact_.mul(exact_.positive(comparison.compares), bits.combinations));
    projection.comparisons.push_back(comparison);
  };
  if (const auto *bit = std::get_if<QubitEquals>(&projection.accept)) {
    const auto polarity = [](const QubitEquals &condition) { return condition.value == 1; };
    const QubitEquals rejectWhen = bit->qubit == (1 - bit->value);
    const auto predicate = circuit::passes::controlConjunction(llvm::ArrayRef(projection.controls),
                                                               llvm::ArrayRef(rejectWhen), wireKey, polarity);
    if (!predicate)
      return {};
    if (bit->qubit.loop_ == 0 && registers_[bit->qubit.register_].width == zero) {
      reject("Bit postselection needs a live qubit");
      return {};
    }
    projection.kept = one;
    projection.additionalBitControls = static_cast<unsigned>(predicate->size() - projection.controls.size());
  } else if (std::holds_alternative<RejectAll>(projection.accept)) {
    projection.kept = one;
  } else if (const auto *full = std::get_if<FullRangeProjection>(&projection.accept)) {
    const auto extents = scope_->answer(scope_->queries.extents(full->shape));
    if (!extents) {
      failed_ = true;
      return {};
    }
    for (const auto &[component, extent] : llvm::enumerate(*extents)) {
      const auto size = exact_.size(extent);
      compare({.width = exact_.width(size),
               .threshold = size,
               .compares = circuit::hasPadding(exact_, size),
               .rejects = zero,
               .component = static_cast<unsigned>(component),
               .rejectsAtLeast = true});
    }
  } else {
    const auto &interval = std::get<IntervalProjection>(projection.accept);
    const auto reg = coordinateRegister(interval.axis);
    const auto width = registers_[reg].width;
    const auto capacity = exact_.pow(integer(2), width);
    const auto belowCapacity = [&](math::XId bound) { return exact_.positive(exact_.sub(capacity, bound)); };
    const auto test = [&](math::XId bound, bool rejectAtLeast) {
      auto compared = exact_.mul(exact_.positive(bound), belowCapacity(bound));
      auto unconditional =
          rejectAtLeast ? exact_.sub(one, exact_.positive(bound)) : exact_.sub(one, belowCapacity(bound));
      const auto threshold = exact_.max(one, bound);
      for (const auto &control : projection.controls) {
        if (control.qubit.register_ != reg || varies(control.qubit))
          continue;
        // A threshold with only its top bit set reads that wire directly.
        const auto top = integer(static_cast<std::int64_t>(control.qubit.position_));
        const auto atTop = exact_.sub(one, present(exact_.sub(width, exact_.add(top, one))));
        const auto usesTop = exact_.sub(one, present(exact_.sub(exact_.tz(threshold), top)));
        const auto overlaps = exact_.mul(compared, exact_.mul(atTop, usesTop));
        compared = exact_.sub(compared, overlaps);
        if ((control.value == 1) == rejectAtLeast)
          unconditional = exact_.add(unconditional, overlaps);
      }
      compare({.width = width,
               .threshold = threshold,
               .compares = compared,
               .rejects = unconditional,
               .rejectsAtLeast = rejectAtLeast});
    };
    if (interval.clipsToSupport && projection.controls.empty()) {
      const auto nonempty = exact_.positive(exact_.sub(interval.high, interval.low));
      compare({.width = width,
               .threshold = interval.low,
               .compares = exact_.mul(nonempty, exact_.positive(interval.low)),
               .rejects = zero,
               .rejectsAtLeast = false});
      compare({.width = width,
               .threshold = interval.high,
               .compares = exact_.mul(nonempty, belowCapacity(interval.high)),
               .rejects = exact_.sub(one, nonempty),
               .rejectsAtLeast = true});
    } else {
      test(interval.low, false);
      test(interval.high, true);
    }
  }
  const auto presence = exact_.positive(projection.kept);
  if (presence == zero)
    return {};
  if (auto *bit = std::get_if<QubitEquals>(&projection.accept)) {
    bit->qubit.circuit_ = nullptr;
  }
  for (auto &control : projection.controls) {
    control.qubit.circuit_ = nullptr;
  }
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back(
      {.contents = std::move(projection), .mayBeEmpty = true, .reversible = false, .barrierPresent = presence});
  return view;
}

std::optional<Circuit::SequenceView> Circuit::partitionProjection(SequenceView view, std::size_t loop) {
  const auto *projection = std::get_if<Projection>(&sequenceNodes_[view.node].contents);
  const auto &range = loopBounds_[loop];
  if (!projection || !projection->alias || projection->alias->loop != loop || projection->priceNeedsPlacement ||
      !range.fullRegister || range.usesIndex)
    return std::nullopt;

  // Only the trip at the fixed position can alias. Bind that trip before normalizing
  // the predicate and leave the two disjoint ranges compact.
  const auto position = projection->alias->position;
  auto distinct = *projection;
  distinct.alias.reset();
  auto coincident = distinct;
  const auto bind = [&](QubitEquals &condition) {
    if (condition.qubit.loop_ == loop) {
      condition.qubit.loop_ = 0;
      condition.qubit.position_ = position;
    }
  };
  bind(std::get<QubitEquals>(coincident.accept));
  llvm::for_each(coincident.controls, bind);

  const auto at = exact_.number(math::Rational(math::Integer::from_natural(position)));
  const auto next = exact_.add(at, integer(1));
  const auto remaining = exact_.sub(range.bound, at);
  const auto before = position == 0 ? integer(0) : exact_.sub(at, exact_.max(integer(0), exact_.neg(remaining)));
  const auto after = exact_.max(integer(0), exact_.sub(range.bound, next));
  const auto disjoint = recordProjection(std::move(distinct));
  const auto controls =
      circuit::passes::controlConjunction(llvm::ArrayRef(coincident.controls), {}, wireKey,
                                          [](const QubitEquals &condition) { return condition.value == 1; });
  SequenceView coincides;
  if (controls) {
    coincident.controls = *controls;
    coincides = recordProjection(std::move(coincident));
  }
  return concatenate({repeated({.body = disjoint, .copies = before, .loop = loop, .start = integer(0)}),
                      choose(exact_.positive(remaining), coincides, {}),
                      repeated({.body = disjoint, .copies = after, .loop = loop, .start = next})});
}

void Circuit::countProjection(const Projection &projection, math::XId copies, bool withoutOutsideControls) {
  const auto append = [&](select::GateGroup group) {
    group.count = multiplyUnlessOne(exact_, group.count, copies);
    select::append(exact_, inventory_, group);
  };
  const auto local = static_cast<unsigned>(projection.controls.size());
  if (std::holds_alternative<QubitEquals>(projection.accept) || std::holds_alternative<RejectAll>(projection.accept)) {
    if (!projection.reusesSource || (projection.inheritsControls && !withoutOutsideControls)) {
      append(
          {.kind = select::GateKind::x,
           .controls = projection.additionalBitControls,
           .inForce = local,
           .count = integer(1),
           .cancels = !projection.inheritsControls,
           .occurs = projection.reusesSource ? select::GatePresence::withOutsideControls : select::GatePresence::always,
           .keepsQubit = projection.reusesSource});
    }
    return;
  }
  const auto *full = std::get_if<FullRangeProjection>(&projection.accept);
  const bool tolerant = full && full->checksUntouchedInput;
  const auto *interval = std::get_if<IntervalProjection>(&projection.accept);
  const bool wholeComparison = interval && interval->clipsToSupport && projection.controls.empty();
  for (const auto &comparison : projection.comparisons) {
    if (comparison.compares != integer(0)) {
      const auto bits = circuit::comparisonBits(exact_, comparison.width, comparison.threshold);
      append({.kind = select::GateKind::andGate,
              .count = exact_.mul(comparison.compares, bits.combinations),
              .cancels = !tolerant && !wholeComparison,
              .tolerant = tolerant});
      append({.kind = select::GateKind::x,
              .count = exact_.mul(comparison.compares, exact_.mul(integer(2), bits.invertedCombinations)),
              .cancels = !tolerant && !wholeComparison,
              .tolerant = tolerant});
      append({.kind = select::GateKind::x,
              .controls = 1,
              .inForce = local,
              .count = comparison.compares,
              .cancels = !projection.inheritsControls,
              .tolerant = tolerant});
      if (wholeComparison && !comparison.rejectsAtLeast)
        append({.kind = select::GateKind::x, .count = comparison.compares, .cancels = !projection.inheritsControls});
    }
    if (comparison.rejects != integer(0)) {
      append({.kind = select::GateKind::x,
              .inForce = local,
              .count = comparison.rejects,
              .cancels = !projection.inheritsControls});
    }
  }
}

void Circuit::writeProjection(const Projection &projection) {
  auto &builder = lower_->builder;
  llvm::SmallVector<circuit::Control, 4> local;
  for (const auto &control : projection.controls)
    local.push_back({.qubit = written(control.qubit), .value = control.value == 1});
  if (failed_)
    return;
  const auto *full = std::get_if<FullRangeProjection>(&projection.accept);
  const bool tolerant = full && full->checksUntouchedInput;
  const circuit::CircuitBuilder::Without branches(builder, tolerant ? llvm::ArrayRef(lower_->branches)
                                                                    : llvm::ArrayRef<circuit::Control>{});
  const auto inherit = projection.inheritsControls ? builder.inForce() : llvm::ArrayRef<circuit::Control>{};
  const auto key = [](const circuit::Control &control) { return circuit::passes::keyOf(control.qubit); };
  const auto polarity = [](const circuit::Control &control) { return control.value; };
  const auto controls = circuit::passes::controlConjunction(inherit, llvm::ArrayRef(local), key, polarity);
  if (!controls)
    return;

  const circuit::CircuitBuilder::Uncontrolled outside(builder);
  const auto keepFlag = [&](llvm::ArrayRef<circuit::Control> rejectWhen, mlir::Value flag = {}) {
    if (const auto enabled =
            circuit::passes::controlConjunction(llvm::ArrayRef(*controls), rejectWhen, key, polarity)) {
      if (!flag)
        flag = builder.alloc(1);
      builder.x({.reg = flag, .bit = 0}, *enabled);
      builder.postselect(flag);
    }
  };
  const auto *interval = std::get_if<IntervalProjection>(&projection.accept);
  const auto compare = [&](llvm::ArrayRef<circuit::Qubit> wires, const math::Integer &threshold, bool rejectAtLeast) {
    if (interval && interval->clipsToSupport && projection.controls.empty()) {
      if (rejectAtLeast && compilerFault(CompilerFault::interval_hi_width) && threshold.bits() == wires.size())
        return;
      const auto flag = builder.alloc(1);
      const circuit::Qubit target{.reg = flag, .bit = 0};
      const circuit::CircuitBuilder::Controlled under(builder, *controls);
      circuit::compareAtLeast(builder, wires, threshold, target);
      if (!rejectAtLeast)
        builder.x(target);
      builder.postselect(flag);
      return;
    }
    const auto bits = circuit::comparisonBits(wires.size(), threshold);
    if (!bits) {
      reject("A construction comparison needs a positive threshold fitting its register");
      return;
    }
    if (tolerant) {
      // The untouched-input proof removes the sum's branch controls. Other inherited controls
      // still govern the complete comparator under the legacy selection objective.
      const circuit::CircuitBuilder::Controlled under(builder, *controls);
      flagAtLeast(builder, wires, threshold);
      return;
    }
    if (bits->combinations == 0) {
      keepFlag({circuit::Control{.qubit = wires[bits->first], .value = rejectAtLeast}});
      return;
    }
    // The comparator supplies a fresh scratch predicate, which cannot alias an active control.
    const auto flag = builder.alloc(1);
    circuit::withAtLeast(builder, wires, threshold, [&](circuit::Control predicate) {
      predicate.value = predicate.value == rejectAtLeast;
      keepFlag({predicate}, flag);
    });
  };

  if (const auto *bit = std::get_if<QubitEquals>(&projection.accept)) {
    const auto wire = written(bit->qubit);
    if (failed_)
      return;
    if (projection.reusesSource && controls->empty()) {
      builder.postselect(wire.reg);
    } else {
      keepFlag({circuit::Control{.qubit = wire, .value = bit->value == 0}});
    }
    return;
  }
  if (std::holds_alternative<RejectAll>(projection.accept)) {
    keepFlag({});
    return;
  }
  const auto axis = full ? full->axis : std::get<IntervalProjection>(projection.accept).axis;
  const auto &wires = registers_[coordinateRegister(axis)].qubits;
  if (interval && interval->clipsToSupport && projection.controls.empty()) {
    const auto first = exact_.count(interval->low, lower_->names);
    const auto past = exact_.count(interval->high, lower_->names);
    if (!first || !past) {
      const auto &error = first ? past.error() : first.error();
      failed_ =
          mlir::failed(lower_->declineOrReportFault("lowering a diagonal interval", "cannot lower an interval", error));
      return;
    }
    if (*past <= *first) {
      keepFlag({});
      return;
    }
    if (first->sign() > 0)
      compare(wires, *first, false);
    if (past->bits() <= wires.size())
      compare(wires, *past, true);
    return;
  }
  std::vector<std::vector<circuit::Qubit>> parts;
  if (full) {
    const auto extents = extentsAt(*lower_, full->shape);
    if (mlir::failed(extents)) {
      failed_ = true;
      return;
    }
    parts = components(wires, *extents);
  }
  for (const auto &comparison : projection.comparisons) {
    if (!comparison.component || !compilerFault(CompilerFault::padding_flag_missing)) {
      const auto active = planCountAt(comparison.compares, "a construction comparison condition");
      const auto always = planCountAt(comparison.rejects, "a construction projection condition");
      if (mlir::failed(active) || mlir::failed(always)) {
        failed_ = true;
        return;
      }
      if (!always->is_zero()) {
        keepFlag({});
      } else if (!active->is_zero()) {
        const auto threshold = planCountAt(comparison.threshold, "a construction comparison threshold");
        if (mlir::failed(threshold)) {
          failed_ = true;
          return;
        }
        const auto part = comparison.component ? llvm::ArrayRef(parts[*comparison.component]) : llvm::ArrayRef(wires);
        compare(part, *threshold, comparison.rejectsAtLeast);
      }
    }
  }
}

void Circuit::reuseProjectionSources(SequenceView root) {
  struct Visit {
    SequenceView view;
    bool direct;
  };
  llvm::SmallVector<Visit> pending{{.view = root, .direct = true}};
  llvm::SmallDenseSet<unsigned, 8> changed;
  llvm::SmallDenseSet<std::size_t, 8> seen;
  const auto one = integer(1);
  while (!pending.empty()) {
    const auto [next, direct] = pending.pop_back_val();
    if (next.node == 0 || !seen.insert(next.node).second)
      continue;
    auto &node = sequenceNodes_[next.node];
    if (const auto *gate = std::get_if<Instruction>(&node.contents)) {
      if (gate->target && !circuit::passes::diagonal(circuitKind(gate->gate, next.reversed)))
        changed.insert(gate->target->register_);
    } else if (const auto *sequence = std::get_if<SequenceParts>(&node.contents)) {
      const auto add = [&](SequenceView part) {
        part.reversed = part.reversed != next.reversed;
        pending.push_back({.view = part, .direct = direct});
      };
      if (next.reversed)
        llvm::for_each(llvm::reverse(sequence->parts), add);
      else
        llvm::for_each(sequence->parts, add);
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&node.contents)) {
      pending.push_back({.view = repeat->body, .direct = false});
    } else if (const auto *placement = std::get_if<SequencePlacement>(&node.contents)) {
      pending.push_back({.view = placement->view, .direct = false});
    } else if (const auto *choice = std::get_if<SequenceChoice>(&node.contents)) {
      pending.push_back({.view = choice->no, .direct = false});
      pending.push_back({.view = choice->yes, .direct = false});
    } else if (auto *projection = std::get_if<Projection>(&node.contents);
               direct && projection && projection->controls.empty()) {
      const auto *bit = std::get_if<QubitEquals>(&projection->accept);
      if (!bit || bit->value != 0)
        continue;
      const auto &wire = bit->qubit;
      const auto &reg = registers_[wire.register_];
      // Only a kept flag owned by this declaration is guaranteed to stay disjoint from the caller's data output.
      if (wire.register_ < 2 || wire.loop_ != 0 || wire.position_ != 0 || reg.temporary || reg.width != one ||
          changed.contains(wire.register_))
        continue;
      projection->reusesSource = true;
      projection->kept = integer(0);
    }
  }
}

} // namespace marble::construct::declaration
