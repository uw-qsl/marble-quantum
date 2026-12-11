#include "Construct/CircuitInterpretation.h"

#include "Construct/Registers.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::construct::declaration {

void Circuit::Interpreter::amplitude(Term term, std::source_location source) {
  auto &exact = placement_.exact_;
  const auto inScope = [&](math::ExprId value) { return placement_.scalar(value); };
  const bool takesSign = reading_.node(term).operation == Operation::sign;
  const auto value =
      takesSign ? reading_.exactValue(reading_.operands(term).front(), inScope) : reading_.exactValue(term, inScope);
  if (!value) {
    (void)reading_.fault("Amplitude multiplication needs an exact unit", source);
    return;
  }
  const auto verdict =
      takesSign ? (reading_.provedNonzero(*value) ? math::Truth::no : exact.equals(*value, placement_.integer(0)))
                : exact.equals(exact.abs(*value), placement_.integer(1));
  if (verdict == math::Truth::unknown) {
    if (auto *reason = placement_.scope_->undecidedConstructionReason; reason && reason->empty())
      *reason = "whether the amplitude multiplier has unit modulus";
    return;
  }
  if ((verdict == math::Truth::yes) == takesSign) {
    (void)reading_.fault("Amplitude multiplication requires a unit phase", source);
    return;
  }
  if (const auto angle = phaseOf(exact, exact.arg(*value)))
    placement_.emit(Gate::gphase, std::nullopt, angle);
}

bool Circuit::Interpreter::addControl(QubitEquals control) {
  const auto wire = wireKey(control);
  const auto [active, added] = activeControls_.try_emplace(wire, control.value);
  if (!added)
    return active->second == control.value;
  const auto [known, inserted] = bitScopes_.try_emplace({scope_, wire, control.value}, nextScope_ + 1);
  nextScope_ += inserted;
  scope_ = known->second;
  placement_.controls_.push_back(control);
  return true;
}

void Circuit::Interpreter::restoreControls(std::size_t count) {
  for (const auto &control : llvm::ArrayRef(placement_.controls_).drop_front(count))
    activeControls_.erase(wireKey(control));
  placement_.controls_.truncate(count);
}

void Circuit::Interpreter::addControlSlice(ControlSlice slice) {
  if (slice.width == placement_.integer(0) || llvm::is_contained(placement_.controlSlices_, slice))
    return;
  const auto [known, inserted] =
      sliceScopes_.try_emplace({scope_, slice.registerId, slice.start.value, slice.width.value}, nextScope_ + 1);
  nextScope_ += inserted;
  scope_ = known->second;
  placement_.controlSlices_.push_back(slice);
}

Circuit::SequenceView Circuit::Interpreter::read(Term circuit) {
  using Frame = TraversalFrame<Term, SequenceView>;
  return Frame::run(circuit, [&](Term term) -> Frame {
    const auto key = std::pair(term.position, scope_);
    const bool inputChanged = placement_.inputMayHaveChanged_;
    if (const auto known = interpreted_.find(key); known != interpreted_.end()) {
      if (const auto &prepared = known->second[inputChanged]) {
        placement_.inputMayHaveChanged_ = prepared->changedInput;
        co_return prepared->view;
      }
    }
    const auto &entry = reading_.node(term);
    const auto operands = reading_.operands(term);
    placement_.beginSequenceFrame();
    const auto finish = [&] {
      const auto view = placement_.endSequenceFrame();
      interpreted_[key][inputChanged] = Interpreted{.view = view, .changedInput = placement_.inputMayHaveChanged_};
      return view;
    };
    if (entry.operation == Operation::sequence) {
      for (const auto part : operands)
        placement_.appendSequence(co_await part);
      co_return finish();
    }
    if (entry.operation == Operation::inverse) {
      const auto nested = co_await operands.front();
      placement_.appendSequence({.node = nested.node, .reversed = !nested.reversed});
      co_return finish();
    }
    if (entry.operation == Operation::repeat) {
      const auto zero = placement_.integer(0);
      const auto bounds = operands[0];
      auto first = zero;
      auto extent = zero;
      if (reading_.node(bounds).operation == Operation::interval) {
        const auto interval = reading_.operands(bounds);
        first = scalar(interval[0]);
        extent = placement_.exact_.sub(scalar(interval[1]), first);
      } else {
        const auto range = reading_.range(bounds);
        extent = placement_.scalar(range.size());
        if (const auto low = range.lower_bound())
          first = placement_.scalar(*low);
      }
      const auto length = placement_.exact_.max(zero, extent);
      if (length == zero)
        co_return finish();
      const auto loop = placement_.beginRepeat(length, first, std::nullopt);
      const llvm::SaveAndRestore nestedScope(scope_, ++nextScope_);
      reading_.bind(operands[1], placement_.indexValue(math::Integer(0), loop));
      activeRepeats_.try_emplace(operands[1].position, loop);
      const auto body = co_await operands[2];
      // The repeat reducer reads the already-reduced statements of one trip.
      const auto *parts = std::get_if<SequenceParts>(&placement_.sequenceNodes_[body.node].contents);
      if (parts && !body.reversed)
        placement_.sequenceFrames_.back().pending = parts->parts;
      else
        placement_.appendSequence(body);
      activeRepeats_.erase(operands[1].position);
      placement_.endRepeat();
      co_return finish();
    }
    if (entry.operation == Operation::branch) {
      if (const auto bit = wireTest(operands[0])) {
        if (operands[1] == operands[2]) {
          placement_.appendSequence(co_await operands[1]);
          co_return finish();
        }
        const auto both = [&](bool other) { return other ? 1 - bit->value : bit->value; };
        const auto before = placement_.controls_.size();
        for (const bool other : {false, true}) {
          const llvm::SaveAndRestore nestedScope(scope_);
          if (addControl(bit->qubit == both(other)))
            placement_.appendSequence(co_await operands[other ? 2 : 1]);
          restoreControls(before);
        }
        co_return finish();
      }
      const auto proof = reading_.decide(operands[0]);
      if (proof.truth != math::Tri::unknown) {
        placement_.appendSequence(co_await operands[proof.truth == math::Tri::true_ ? 1 : 2]);
        co_return finish();
      }
      const auto test = scalar(operands[0]);
      const auto closed = natural(test);
      if (closed) {
        placement_.appendSequence(co_await operands[*closed != 0 ? 1 : 2]);
        co_return finish();
      }
      const auto yes = co_await operands[1];
      const auto no = co_await operands[2];
      placement_.appendSequence(placement_.choose(test, yes, no));
      co_return finish();
    }
    if (entry.operation == Operation::controlled) {
      const llvm::SaveAndRestore nestedScope(scope_);
      bool enabled = true;
      const auto before = placement_.controls_.size();
      const auto slicesBefore = placement_.controlSlices_.size();
      if (reading_.node(operands[0]).sort == Sort::qubits) {
        const auto slice = qubits(operands[0]);
        if (slice.selected) {
          for (const auto bit : *slice.selected)
            enabled &= addControl(Qubit(placement_, slice.reg, bit) == 1);
        } else {
          addControlSlice({.registerId = slice.reg, .start = slice.start, .width = slice.width});
        }
      } else if (const auto control = wireTest(operands[0])) {
        enabled = addControl(*control);
      } else {
        enabled = reading_.holds(operands[0]);
      }
      if (enabled)
        placement_.appendSequence(co_await operands[1]);
      restoreControls(before);
      placement_.controlSlices_.truncate(slicesBefore);
      co_return finish();
    }
    if (entry.operation == Operation::keptStorage || entry.operation == Operation::computeUseUncompute) {
      const bool temporaryStorage = entry.operation == Operation::computeUseUncompute;
      const auto temporary = operands.front();
      const auto width = scalar(reading_.operands(temporary).front());
      const auto reg = placement_.allocate(width, temporaryStorage);
      const llvm::SaveAndRestore temporaryScope(scope_, ++nextScope_);
      registersInScope_.try_emplace(temporary.position, reg);
      if (!temporaryStorage) {
        placement_.appendSequence(co_await operands[1]);
        registersInScope_.erase(temporary.position);
        co_return finish();
      }
      auto controls = std::exchange(placement_.controls_, {});
      auto activeControls = std::exchange(activeControls_, llvm::DenseMap<WireKey, int>());
      auto controlSlices = std::exchange(placement_.controlSlices_, {});
      SequenceView computation;
      {
        const llvm::SaveAndRestore outside(placement_.outsideControls_, false);
        const llvm::SaveAndRestore computeScope(scope_, ++nextScope_);
        computation = co_await operands[1];
      }
      placement_.appendSequence(computation);
      placement_.controls_ = std::move(controls);
      activeControls_ = std::move(activeControls);
      placement_.controlSlices_ = std::move(controlSlices);
      placement_.appendSequence(co_await operands[2]);
      if (!placement_.sequenceNodes_[computation.node].lifetimeOnly)
        placement_.appendSequence({.node = computation.node, .reversed = !computation.reversed});
      registersInScope_.erase(temporary.position);
      placement_.trackLifetime({.registerId = reg, .opens = false});
      co_return finish();
    }
    if (entry.operation == Operation::h || entry.operation == Operation::x || entry.operation == Operation::z) {
      const auto gate = entry.operation == Operation::h ? Gate::h : entry.operation == Operation::x ? Gate::x : Gate::z;
      const auto target = operands.front();
      if (reading_.node(target).sort == Sort::qubits)
        emitList(qubits(target), std::nullopt, gate, false);
      else
        placement_.emit(gate, qubit(target));
      co_return finish();
    }
    if (entry.operation == Operation::relativePhaseAnd) {
      const auto first = wireTest(operands[1]);
      const auto second = wireTest(operands[2]);
      if (!first || !second) {
        (void)reading_.fault("Computing a conjunction needs two qubit tests", entry.source);
      } else {
        const auto before = placement_.controls_.size();
        placement_.controls_.push_back(*first);
        placement_.controls_.push_back(*second);
        placement_.emit(Gate::computeAnd, qubit(operands[0]));
        placement_.controls_.truncate(before);
      }
      co_return finish();
    }
    if (entry.operation == Operation::cx) {
      if (reading_.node(operands[0]).sort == Sort::qubits) {
        const auto controls = qubits(operands[0]);
        const auto targets = qubits(operands[1]);
        if (controls.width != targets.width &&
            placement_.exact_.equals(controls.width, targets.width) != math::Truth::yes)
          (void)reading_.fault("The CNOT qubit lists must have equal lengths", entry.source);
        else
          emitList(controls, targets, Gate::x, false);
      } else {
        placement_.emitControlledX(qubit(operands[0]), qubit(operands[1]));
      }
      co_return finish();
    }
    if (entry.operation == Operation::parityInto) {
      const auto target = qubit(operands[0]);
      const auto controls = qubits(operands[1]);
      if (target.loop_ != 0 || target.positionInRepeat_ != math::XId{}) {
        placement_.needsBindings_ = true;
        co_return finish();
      }
      const auto position = placement_.exact_.number(math::Rational(math::Integer::from_natural(target.position_)));
      emitList(controls, RegisterSlice{.reg = target.register_, .start = position, .width = placement_.integer(1)},
               Gate::x, true);
      co_return finish();
    }
    if (entry.operation == Operation::amplitude) {
      amplitude(operands.front(), entry.source);
      co_return finish();
    }
    if (entry.operation == Operation::postselectPredicates) {
      const auto axis = coordinate(operands[0]);
      const auto predicates = reading_.predicateSupport(operands[1]);
      if (!placement_.controls_.empty() || !placement_.controlSlices_.empty() || !placement_.outsideControls_ ||
          !placement_.repeats_.empty())
        (void)reading_.fault("Project predicate factors at circuit scope on the matched coordinate", entry.source);
      else if (axis && predicates)
        placement_.recordPredicateProjection(*axis, predicates);
      else if (!placement_.scope_->failed)
        (void)reading_.fault("Project a coordinate using predicates that have a value", entry.source);
      co_return finish();
    }
    if (entry.operation == Operation::encodePartitionWeights) {
      const auto axis = coordinate(operands[0]);
      auto plan = reading_.intervalPartitions(operands[1]);
      if (!placement_.controls_.empty() || !placement_.controlSlices_.empty() || !placement_.outsideControls_ ||
          !placement_.repeats_.empty())
        (void)reading_.fault("Encode interval partition weights at circuit scope on the matched coordinate",
                             entry.source);
      else if (axis && plan)
        placement_.recordThresholdRotations(*axis, std::move(plan));
      else if (!placement_.scope_->failed)
        (void)reading_.fault("Encode interval partition weights on a coordinate with existing partitions",
                             entry.source);
      co_return finish();
    }
    if (entry.operation == Operation::applyPhase) {
      const auto inScope = [&](math::ExprId value) { return placement_.scalar(value); };
      if (const auto value = reading_.exactValue(operands.front(), inScope)) {
        if (const auto angle = phaseOf(placement_.exact_, placement_.exact_.arg(*value)))
          placement_.emit(Gate::gphase, std::nullopt, angle);
      } else if (!placement_.scope_->failed) {
        (void)reading_.fault("Apply the phase of an exact coefficient", entry.source);
      }
      co_return finish();
    }
    if (entry.operation == Operation::phaseBy) {
      const auto inScope = [&](math::ExprId value) { return placement_.scalar(value); };
      if (const auto angle = reading_.exactValue(operands.front(), inScope)) {
        if (const auto turned = phaseOf(placement_.exact_, *angle))
          placement_.emit(Gate::gphase, std::nullopt, turned);
      } else if (!placement_.scope_->failed) {
        (void)reading_.fault("Apply a phase by an exact angle", entry.source);
      }
      co_return finish();
    }
    if (entry.operation == Operation::postselect) {
      const auto test = operands.front();
      const auto bit = wireTest(test);
      const bool readsRange = reading_.node(test).operation == Operation::in;
      if (!bit && !readsRange) {
        const auto proof = reading_.decide(test);
        if (proof.truth == math::Tri::false_) {
          placement_.rejectUnderControls();
        } else if (proof.truth == math::Tri::unknown) {
          if (auto *reason = placement_.scope_->undecidedConstructionReason; reason && reason->empty())
            *reason = proof.reason;
        }
        co_return finish();
      }
      const auto controlsBefore = placement_.controls_.size();
      for (const auto &slice : placement_.controlSlices_) {
        const auto start = natural(slice.start);
        const auto width = natural(slice.width);
        if (!start || !width) {
          placement_.needsBindings_ = true;
          placement_.controls_.truncate(controlsBefore);
          co_return finish();
        }
        if (!placement_.exact_.context().spend_ops(math::SaturatingCount(*width), "placing projection controls")) {
          placement_.controls_.truncate(controlsBefore);
          co_return finish();
        }
        for (std::uint64_t position = 0; position < *width; ++position) {
          if (!math::check_for_compilation_stop(placement_.exact_.context())) {
            placement_.controls_.truncate(controlsBefore);
            co_return finish();
          }
          placement_.controls_.push_back(Qubit(placement_, slice.registerId, *start + position) == 1);
        }
      }
      if (bit) {
        placement_.project(*bit);
      } else {
        const auto condition = reading_.operands(test);
        const auto bounds = condition[1];
        if (reading_.node(bounds).operation == Operation::intervalLimits) {
          const auto axis = coordinate(condition[0]);
          const auto interval = reading_.intervalSupport(reading_.operands(bounds).front());
          if (axis && interval)
            placement_.project(IntervalProjection{
                .axis = *axis, .low = interval->lower, .high = interval->upper, .clipsToSupport = true});
          else if (!placement_.scope_->failed)
            (void)reading_.fault("Project a coordinate onto a comparison range that has a value", entry.source);
        } else {
          placement_.postselect(reading_.formula(condition[0]).in(reading_.range(bounds)));
        }
      }
      placement_.controls_.truncate(controlsBefore);
      co_return finish();
    }
    (void)reading_.fault("Return a circuit term", entry.source);
    co_return finish();
  });
}

void Circuit::interpret(Reading &reading, Term circuit) { appendSequence(Interpreter(*this, reading).read(circuit)); }

// The words read() takes (its verbs, the qubit words of readOperand() and qubit(), the qubit test of wireTest()); a
// circuit with any other word of the vocabulary (CircuitWords.h: a fresh register, a state, an arithmetic verb, a test
// of a register's value, compute_use_uncompute of a computation) is read into the step list (ConstructionAdapter.cpp).
// Kept in step with read() and readOperand().
bool Circuit::reads(const Reading &reading, Term circuit) {
  static constexpr std::array verbs{Operation::sequence,
                                    Operation::inverse,
                                    Operation::repeat,
                                    Operation::branch,
                                    Operation::controlled,
                                    Operation::keptStorage,
                                    Operation::computeUseUncompute,
                                    Operation::h,
                                    Operation::x,
                                    Operation::z,
                                    Operation::relativePhaseAnd,
                                    Operation::cx,
                                    Operation::parityInto,
                                    Operation::amplitude,
                                    Operation::postselectPredicates,
                                    Operation::encodePartitionWeights,
                                    Operation::applyPhase,
                                    Operation::phaseBy,
                                    Operation::postselect};
  static constexpr std::array qubitWords{Operation::where,  Operation::from,      Operation::lowest,
                                         Operation::qubits, Operation::temporary, Operation::qubitAt};
  const auto isQubits = [](Sort sort) { return sort == Sort::qubits || sort == Sort::qubit; };
  llvm::SmallVector<Term> pending{circuit};
  llvm::SmallDenseSet<std::size_t, 16> seen;
  while (!pending.empty()) {
    const auto term = pending.pop_back_val();
    if (!seen.insert(term.position).second)
      continue;
    const auto &entry = reading.node(term);
    const auto parts = reading.operands(term);
    if (entry.sort == Sort::circuit || entry.sort == Sort::reversibleCircuit) {
      if (!llvm::is_contained(verbs, entry.operation))
        return false;
      // compute_use_uncompute(storage, compute, use, inverse): the vocabulary's has no storage operand.
      if (entry.operation == Operation::computeUseUncompute &&
          (parts.size() != 4 || reading.node(parts.front()).operation != Operation::temporary))
        return false;
    } else if (isQubits(entry.sort)) {
      if (!llvm::is_contained(qubitWords, entry.operation))
        return false;
    } else if (entry.operation != Operation::wireIs && entry.operation != Operation::width &&
               llvm::any_of(parts, [&](Term part) { return isQubits(reading.node(part).sort); })) {
      return false;
    }
    llvm::append_range(pending, parts);
  }
  return true;
}

} // namespace marble::construct::declaration
