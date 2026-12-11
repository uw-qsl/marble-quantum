#include "Construct/CircuitInterpretation.h"

#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::declaration {

std::optional<std::uint64_t> Circuit::Interpreter::natural(math::XId value) const {
  const auto number = placement_.exact_.rational(value);
  if (!number || !number->is_integer())
    return std::nullopt;
  return number->numerator().as_natural_at_most(UINT64_MAX);
}

std::optional<Axis> Circuit::Interpreter::coordinate(Term term) const {
  if (reading_.node(term).operation == Operation::row)
    return Axis::row;
  if (reading_.node(term).operation == Operation::column)
    return Axis::column;
  return std::nullopt;
}

Circuit::Interpreter::RegisterSlice Circuit::Interpreter::qubits(Term term) {
  return std::get<RegisterSlice>(readOperand(term));
}

math::XId Circuit::Interpreter::scalar(Term term) { return std::get<math::XId>(readOperand(term)); }

Circuit::Interpreter::RegisterSlice Circuit::Interpreter::slice(Term selection, RegisterSlice base, math::XId index) {
  auto &exact = placement_.exact_;
  const bool from = reading_.node(selection).operation == Operation::from;
  if (base.selected) {
    const auto position = natural(index);
    if (!position || *position > base.selected->size()) {
      (void)reading_.fault("A qubit slice must stay inside its register", reading_.node(selection).source);
      return base;
    }
    if (from)
      base.selected->erase(base.selected->begin(), base.selected->begin() + static_cast<std::ptrdiff_t>(*position));
    else
      base.selected->resize(*position);
    base.width = exact.number(math::Rational(math::Integer::from_natural(base.selected->size())));
  } else if (from) {
    base.start = exact.add(base.start, index);
    base.width = exact.sub(base.width, index);
  } else {
    base.width = index;
  }
  return base;
}

std::optional<Circuit::Interpreter::Threshold> Circuit::Interpreter::threshold(Term selection) const {
  const auto parts = reading_.operands(selection);
  auto predicate = parts[2];
  bool negated = false;
  while (reading_.node(predicate).operation == Operation::negation) {
    predicate = reading_.operands(predicate).front();
    negated = !negated;
  }
  const auto test = reading_.node(predicate).operation;
  if (test != Operation::less && test != Operation::atMost && test != Operation::greater && test != Operation::atLeast)
    return std::nullopt;
  const auto compared = reading_.operands(predicate);
  const bool onLeft = compared[0] == parts[1];
  if (onLeft == (compared[1] == parts[1]))
    return std::nullopt;
  const bool less = test == Operation::less || test == Operation::atMost;
  const bool strict = test == Operation::less || test == Operation::greater;
  const bool prefix = (onLeft == less) != negated;
  const bool inclusive = (!strict) != negated;
  return Threshold{.bound = compared[onLeft ? 1 : 0], .prefix = prefix, .afterEndpoint = prefix == inclusive};
}

Circuit::Interpreter::RegisterSlice Circuit::Interpreter::clip(RegisterSlice slice, const Threshold &test,
                                                               math::XId bound) {
  auto &exact = placement_.exact_;
  const auto zero = placement_.integer(0);
  const auto endpoint = test.afterEndpoint ? exact.add(bound, placement_.integer(1)) : bound;
  const auto nonnegative = exact.max(zero, endpoint);
  const auto suffix = exact.max(zero, exact.sub(slice.width, nonnegative));
  const auto clipped = exact.sub(slice.width, suffix);
  if (test.prefix) {
    slice.width = clipped;
  } else {
    slice.start = exact.add(slice.start, clipped);
    slice.width = suffix;
  }
  return slice;
}

Circuit::Interpreter::RegisterSlice Circuit::Interpreter::filter(Term selection, RegisterSlice slice) {
  auto &exact = placement_.exact_;
  const auto zero = placement_.integer(0);
  const auto parts = reading_.operands(selection);
  llvm::SmallVector<Term> pending{parts[2]};
  llvm::SmallDenseSet<std::size_t, 8> seen;
  bool readsPosition = false;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (next == parts[1]) {
      readsPosition = true;
      break;
    }
    if (seen.insert(next.position).second)
      llvm::append_range(pending, reading_.operands(next));
  }
  if (!readsPosition) {
    if (!reading_.holds(parts[2])) {
      slice.width = zero;
      if (slice.selected)
        slice.selected->clear();
    }
    return slice;
  }
  const auto width = natural(slice.width);
  const auto start = natural(slice.start);
  if (!width || !start) {
    placement_.needsBindings_ = true;
    slice.width = zero;
    return slice;
  }
  if (!exact.context().spend_ops(math::SaturatingCount(*width), "selecting qubits with a condition"))
    return slice;
  llvm::SmallVector<std::uint64_t> wires;
  for (std::uint64_t bit = 0; bit < *width && !exact.context().meter_refused(); ++bit) {
    if (!math::check_for_compilation_stop(exact.context())) {
      return slice;
    }
    reading_.bind(parts[1], placement_.indexValue(math::Integer::from_natural(bit), 0));
    if (reading_.holds(parts[2]))
      wires.push_back(slice.selected ? (*slice.selected)[bit] : *start + bit);
  }
  slice.start = zero;
  slice.width = exact.number(math::Rational(math::Integer::from_natural(wires.size())));
  slice.selected.emplace(std::move(wires));
  return slice;
}

Circuit::Interpreter::Operand Circuit::Interpreter::readOperand(Term term) {
  using Frame = TraversalFrame<Term, Operand>;
  auto &exact = placement_.exact_;
  llvm::DenseMap<std::size_t, Operand> values;
  return Frame::run(term, [&](Term value) -> Frame {
    if (const auto previous = values.find(value.position); previous != values.end())
      co_return previous->second;
    const auto &entry = reading_.node(value);
    const auto operation = entry.operation;
    const auto parts = reading_.operands(value);
    const auto save = [&](Operand result) {
      values.try_emplace(value.position, result);
      return result;
    };
    if (entry.sort == Sort::qubits) {
      if (operation == Operation::where || operation == Operation::from || operation == Operation::lowest) {
        auto previous = co_await parts.front();
        auto base = std::get<RegisterSlice>(std::move(previous));
        if (operation == Operation::where) {
          if (!base.selected) {
            if (const auto cutoff = threshold(value)) {
              const auto bound = std::get<math::XId>(co_await cutoff->bound);
              co_return save(clip(std::move(base), *cutoff, bound));
            }
          }
          co_return save(filter(value, std::move(base)));
        }
        const auto index = co_await parts[1];
        co_return save(slice(value, std::move(base), std::get<math::XId>(index)));
      }
      unsigned reg = 0;
      if (operation == Operation::qubits) {
        if (const auto axis = coordinate(parts.front()))
          reg = placement_.coordinateRegister(*axis);
        else
          (void)reading_.fault("Use a row or column register", entry.source);
      } else if (const auto temporary = registersInScope_.find(value.position); temporary != registersInScope_.end()) {
        reg = temporary->second;
      } else {
        (void)reading_.fault("Use a register in its scope", entry.source);
      }
      co_return save(
          RegisterSlice{.reg = reg, .start = placement_.integer(0), .width = placement_.registers_[reg].width});
    }
    if (operation == Operation::width)
      co_return save(std::get<RegisterSlice>(co_await parts.front()).width);
    if (operation == Operation::add || operation == Operation::subtract || operation == Operation::multiply) {
      const auto left = std::get<math::XId>(co_await parts[0]);
      const auto right = std::get<math::XId>(co_await parts[1]);
      if (operation == Operation::add)
        co_return save(exact.add(left, right));
      if (operation == Operation::multiply)
        co_return save(exact.mul(left, right));
      co_return save(exact.sub(left, right));
    }
    if (operation == Operation::truth)
      co_return save(placement_.integer(entry.literal.magnitude == 0 ? 0 : 1));
    co_return save(placement_.scalar(reading_.formula(value)));
  });
}

Qubit Circuit::Interpreter::wire(const RegisterSlice &slice, math::XId bit) {
  if (slice.selected) {
    const auto index = natural(bit);
    if (!index || *index >= slice.selected->size()) {
      placement_.reject("A qubit position must be inside the selected qubits");
      return Qubit(placement_, slice.reg, 0);
    }
    return Qubit(placement_, slice.reg, (*slice.selected)[*index]);
  }
  auto &exact = placement_.exact_;
  const auto index = exact.rational(bit);
  const auto width = exact.rational(slice.width);
  if ((index && index->sign() < 0) || bit == slice.width || (index && width && *index >= *width)) {
    placement_.reject("A qubit position must be inside the selected qubits");
    return Qubit(placement_, slice.reg, 0);
  }
  const auto position = exact.add(slice.start, bit);
  const auto fixed = natural(position);
  const auto loop = fixed || placement_.repeats_.empty() ? 0 : placement_.repeats_.back();
  Qubit wire(placement_, slice.reg, fixed.value_or(0), loop);
  if (!fixed)
    wire.positionInRepeat_ = position;
  if ((!index || !width) &&
      (slice.start != placement_.integer(0) || slice.width != placement_.registers_[slice.reg].width)) {
    wire.indexInSlice_ = bit;
    wire.sliceWidth_ = slice.width;
  }
  return wire;
}

Qubit Circuit::Interpreter::qubit(Term term) {
  const auto &entry = reading_.node(term);
  if (entry.operation != Operation::qubitAt) {
    (void)reading_.fault("Take a qubit at a position in its register", entry.source);
    return Qubit(placement_, 0, 0);
  }
  const auto arguments = reading_.operands(term);
  const auto slice = qubits(arguments[0]);
  const auto zero = placement_.integer(0);
  if (!slice.selected && slice.start == zero && slice.width == placement_.registers_[slice.reg].width) {
    if (const auto found = activeRepeats_.find(arguments[1].position); found != activeRepeats_.end()) {
      auto &range = placement_.loopBounds_[found->second];
      if (range.first == zero && range.bound == slice.width &&
          (!range.fullRegister || range.fullRegister == slice.reg)) {
        if (slice.width == placement_.integer(1))
          return Qubit(placement_, slice.reg, 0);
        range.fullRegister = slice.reg;
        return Qubit(placement_, slice.reg, 0, found->second);
      }
    }
  }
  const auto previous = placement_.needsBindings_;
  const auto position = scalar(arguments[1]);
  // A repeat with a varying position still prices one gate per trip.
  placement_.needsBindings_ = previous;
  return wire(slice, position);
}

std::optional<QubitEquals> Circuit::Interpreter::wireTest(Term term) {
  auto operands = reading_.operands(term);
  auto operation = reading_.node(term).operation;
  bool negated = false;
  while (operation == Operation::negation) {
    negated = !negated;
    term = operands.front();
    operands = reading_.operands(term);
    operation = reading_.node(term).operation;
  }
  if (operation != Operation::wireIs)
    return std::nullopt;
  const auto bit = natural(scalar(operands[1]));
  if (!bit || *bit > 1) {
    (void)reading_.fault("A qubit test must compare with zero or one", reading_.node(term).source);
    return std::nullopt;
  }
  return qubit(operands[0]) == static_cast<int>(negated != (*bit != 0));
}

void Circuit::Interpreter::emitList(const RegisterSlice &primary, std::optional<RegisterSlice> secondary, Gate gate,
                                    bool parity) {
  const auto zero = placement_.integer(0);
  const auto one = placement_.integer(1);
  if (primary.width == zero)
    return;
  if (primary.selected || (secondary && secondary->selected)) {
    const auto width = natural(primary.width);
    if (!width) {
      placement_.needsBindings_ = true;
      return;
    }
    for (std::uint64_t bit = 0; bit < *width; ++bit) {
      if (placement_.exact_.context().meter_refused())
        return;
      const auto position = placement_.exact_.number(math::Rational(math::Integer::from_natural(bit)));
      const auto first = wire(primary, position);
      if (secondary) {
        const auto second = wire(*secondary, parity ? zero : position);
        placement_.emitControlledX(first, second);
      } else {
        placement_.emit(gate, first);
      }
    }
    return;
  }
  const bool fullRegister = primary.start == zero && primary.width == placement_.registers_[primary.reg].width;
  const auto id = placement_.beginRepeat(
      primary.width, zero, fullRegister && primary.width != one ? std::optional(primary.reg) : std::nullopt);
  const auto position = [&](const RegisterSlice &slice) {
    if (primary.width == one)
      return wire(slice, zero);
    if (fullRegister && slice.start == zero)
      return Qubit(placement_, slice.reg, 0, id);
    auto &loop = placement_.loopBounds_[id];
    const auto binder = placement_.indexValue(math::Integer(0), id);
    const auto previous = placement_.needsBindings_;
    const auto bit = placement_.scalar(binder);
    placement_.needsBindings_ = previous;
    loop.usesIndex = true;
    return wire(slice, bit);
  };
  const auto first = position(primary);
  if (secondary)
    placement_.emitControlledX(first, parity ? wire(*secondary, zero) : position(*secondary));
  else
    placement_.emit(gate, first);
  placement_.endRepeat();
}

} // namespace marble::construct::declaration
