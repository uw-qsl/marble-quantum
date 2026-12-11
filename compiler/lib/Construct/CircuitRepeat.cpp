#include "Construct/CircuitPlacement.h"

#include "marble/math/RepeatedPhase.h"

#include "Circuit/PassGates.h"
#include "Construct/Registers.h"

namespace marble::construct::declaration {
math::XId Circuit::sameOperands(const Instruction &before, const Instruction &after) {
  const auto one = integer(1);
  const auto zero = integer(0);
  if (before.cancelsOutsideControls != after.cancelsOutsideControls ||
      before.target.has_value() != after.target.has_value() || before.controlSlices != after.controlSlices) {
    return zero;
  }
  const auto sameQubit = [&](Qubit left, Qubit right) {
    if (left.circuit_ != right.circuit_ || left.register_ != right.register_ || left.loop_ != right.loop_) {
      return zero;
    }
    const auto a = positionOf(left);
    const auto b = positionOf(right);
    return a == b ? one : exact_.sub(one, present(exact_.sub(a, b)));
  };
  const auto target = before.target && after.target ? sameQubit(*before.target, *after.target) : one;
  if (target == zero) {
    return zero;
  }
  llvm::SmallDenseMap<std::tuple<const Circuit *, unsigned, std::size_t, int>, std::size_t, 4> labels;
  const auto positions = [&](llvm::ArrayRef<QubitEquals> controls) {
    llvm::SmallVector<circuit::passes::ControlPosition, 4> result;
    for (const auto &control : controls) {
      const auto &qubit = control.qubit;
      const auto label =
          labels.try_emplace({qubit.circuit_, qubit.register_, qubit.loop_, control.value}, labels.size())
              .first->second;
      result.push_back({.label = label, .bit = positionOf(qubit)});
    }
    return result;
  };
  if (before.controls.empty() && after.controls.empty()) {
    return target;
  }
  const auto left = positions(before.controls);
  const auto right = positions(after.controls);
  return multiplyUnlessOne(exact_, target, circuit::passes::sameControlSet(exact_, left, right));
}

std::optional<math::XId> Circuit::angleOf(const Instruction &instruction, bool reversed) {
  return reversed ? instruction.angle.transform([&](math::XId angle) { return exact_.neg(angle); }) : instruction.angle;
}

bool Circuit::areInverseWords(SequenceView left, SequenceView right) {
  using Pair = std::pair<SequenceView, SequenceView>;
  llvm::SmallVector<Pair, 4> pending{{left, right}};
  llvm::SmallDenseSet<std::tuple<std::size_t, unsigned, std::size_t, unsigned>, 8> seen;
  const auto push = [&](SequenceView before, SequenceView after, const Pair &parent) {
    before.reversed = before.reversed != parent.first.reversed;
    after.reversed = after.reversed != parent.second.reversed;
    pending.emplace_back(before, after);
  };
  while (!pending.empty()) {
    const auto pair = pending.pop_back_val();
    const auto [before, after] = pair;
    if (before.node == 0 && after.node == 0) {
      continue;
    }
    const auto &a = sequenceNodes_[before.node];
    const auto &b = sequenceNodes_[after.node];
    if (!a.reversible || !b.reversible) {
      return false;
    }
    if (before.node == after.node && before.reversed != after.reversed) {
      continue;
    }
    if (!seen.insert({before.node, before.reversed, after.node, after.reversed}).second) {
      continue;
    }
    if (const auto *gate = std::get_if<Instruction>(&a.contents)) {
      const auto *inverse = std::get_if<Instruction>(&b.contents);
      if (!inverse ||
          circuit::passes::reduceAdjacent(exact_, circuitKind(gate->gate, before.reversed),
                                          angleOf(*gate, before.reversed), circuitKind(inverse->gate, after.reversed),
                                          angleOf(*inverse, after.reversed))
                  .action != circuit::passes::AdjacentAction::cancel ||
          sameOperands(*gate, *inverse) != integer(1)) {
        return false;
      }
    } else if (const auto *word = std::get_if<SequenceParts>(&a.contents)) {
      const auto *inverse = std::get_if<SequenceParts>(&b.contents);
      if (!inverse || word->parts.size() != inverse->parts.size()) {
        return false;
      }
      const auto last = word->parts.size();
      for (std::size_t index = 0; index < last; ++index) {
        push(word->parts[before.reversed ? index : last - index - 1],
             inverse->parts[after.reversed ? last - index - 1 : index], pair);
      }
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&a.contents)) {
      const auto *inverse = std::get_if<SequenceRepeat>(&b.contents);
      if (!inverse || repeat->copies != inverse->copies || repeat->loop != 0 || inverse->loop != 0) {
        return false;
      }
      push(repeat->body, inverse->body, pair);
    } else if (const auto *choice = std::get_if<SequenceChoice>(&a.contents)) {
      const auto *inverse = std::get_if<SequenceChoice>(&b.contents);
      if (!inverse || choice->condition != inverse->condition) {
        return false;
      }
      push(choice->yes, inverse->yes, pair);
      push(choice->no, inverse->no, pair);
    } else {
      return false;
    }
  }
  return true;
}

std::size_t Circuit::primitivePeriod(llvm::ArrayRef<SequenceView> word) {
  // The prefix function of Knuth–Morris–Pratt considers only the gates written in the period.
  if (word.size() < 2 || !llvm::all_of(word, [&](SequenceView view) {
        return std::holds_alternative<Instruction>(sequenceNodes_[view.node].contents);
      })) {
    return word.size();
  }
  llvm::SmallVector<std::size_t> prefix(word.size(), 0);
  for (std::size_t index = 1; index < word.size(); ++index) {
    auto length = prefix[index - 1];
    auto inverse = word[index];
    inverse.reversed = !inverse.reversed;
    for (;;) {
      if (word[length] == word[index] || areInverseWords(word[length], inverse)) {
        ++length;
        break;
      }
      if (length == 0)
        break;
      length = prefix[length - 1];
    }
    prefix[index] = length;
  }
  const auto period = word.size() - prefix.back();
  return word.size() % period == 0 ? period : word.size();
}

void Circuit::endSequenceRepeat(std::size_t id) {
  const auto frame = sequenceFrames_.pop_back_val();
  const auto body = llvm::ArrayRef(frame.pending);
  const auto one = integer(1);
  const auto zero = integer(0);
  const auto &range = loopBounds_[id];
  if (body.size() == 1) {
    if (const auto partitioned = partitionProjection(body.front(), id)) {
      appendSequence(*partitioned);
      return;
    }
  }
  if (range.usesIndex) {
    // The concrete consumer binds the index before exposing this word. Its
    // operands must never be compared at two positions using one unbound value.
    const auto view = repeated({.body = concatenate(body),
                                .copies = range.bound,
                                .loop = id,
                                .start = range.first,
                                .fullRegister = range.fullRegister});
    if (view.node != 0) {
      sequenceNodes_[view.node].barrierPresent = present(range.bound);
      sequenceNodes_[view.node].reversible = false;
      appendSequence(view);
    }
    return;
  }
  const auto fixedGate = [&](SequenceView view) -> const Instruction * {
    const auto *instruction = std::get_if<Instruction>(&sequenceNodes_[view.node].contents);
    if (!instruction || (instruction->target && instruction->target->loop_ == id) ||
        llvm::any_of(instruction->controls, [&](const QubitEquals &control) { return control.qubit.loop_ == id; })) {
      return nullptr;
    }
    return instruction;
  };
  const auto inverses = [&](SequenceView first, SequenceView last) {
    const auto *a = fixedGate(first);
    const auto *b = fixedGate(last);
    return a && b && sameOperands(*a, *b) == one &&
           circuit::passes::reduceAdjacent(exact_, circuitKind(a->gate, first.reversed), angleOf(*a, first.reversed),
                                           circuitKind(b->gate, last.reversed), angleOf(*b, last.reversed))
                   .action == circuit::passes::AdjacentAction::cancel;
  };
  // If U is independent of the iteration, U V U⁻¹ repeated n times is U Vⁿ U⁻¹.
  std::size_t conjugation = 0;
  while (body.size() - 2 * conjugation > 1 && inverses(body[conjugation], body[body.size() - 1 - conjugation])) {
    ++conjugation;
  }
  auto middle = body.drop_front(conjugation).drop_back(conjugation);
  auto copies = range.bound;
  if (!range.fullRegister) {
    const auto period = primitivePeriod(middle);
    if (period != middle.size()) {
      copies = exact_.mul(copies, exact_.number(math::Rational(math::Integer::from_natural(middle.size() / period))));
      middle = middle.take_front(period);
    }
  }
  auto power = PhasePower{.unit = middle.size() == 1 ? middle.front() : SequenceView{}, .copies = copies};
  if (const auto previous = sequenceNodes_[power.unit.node].phasePower) {
    power.unit = {.node = previous->unit.node, .reversed = previous->unit.reversed != power.unit.reversed};
    power.copies = multiplyUnlessOne(exact_, copies, previous->copies);
  }
  const auto *unit = fixedGate(power.unit);
  SequenceView center;
  auto nonempty = zero;
  if (unit && unit->gate == Gate::gphase) {
    if (const auto angle = angleOf(*unit, power.unit.reversed)) {
      auto phase = *unit;
      const auto repeatedPhase = math::repeat_phase(exact_, *angle, power.copies);
      phase.angle = repeatedPhase.angle;
      nonempty = repeatedPhase.present ? *repeatedPhase.present : present(power.copies);
      const auto combined = recordPhase(std::move(phase), repeatedPhase.present);
      center = repeatedPhase.present ? combined : choose(nonempty, combined, {});
      if (center.node != 0)
        sequenceNodes_[center.node].phasePower = power;
    }
  } else if (middle.size() == 1 && inverses(middle.front(), middle.front())) {
    copies = exact_.mod(copies, integer(2));
    nonempty = present(copies);
    center = choose(nonempty, middle.front(), {});
  } else {
    if (conjugation != 0) {
      nonempty = present(copies);
    }
    const auto loop = loopBounds_[id].fullRegister ? id : 0;
    const auto first = middle.empty() ? nullptr : fixedGate(middle.front());
    const auto last = middle.empty() ? nullptr : fixedGate(middle.back());
    if (middle.size() > 1 && loop == 0 && first && last && sameOperands(*first, *last) == one) {
      const auto joined = circuit::passes::reduceAdjacent(
          exact_, circuitKind(last->gate, middle.back().reversed), angleOf(*last, middle.back().reversed),
          circuitKind(first->gate, middle.front().reversed), angleOf(*first, middle.front().reversed));
      if (joined.action == circuit::passes::AdjacentAction::mergePhase) {
        // P V Q repeated n times is P (V (Q P))^(n-1) V Q. Only the two outside phases keep their original angles.
        Instruction phase = *first;
        phase.angle = joined.angle;
        const auto merged = recordPhase(std::move(phase), math::phase_is_nonidentity(exact_, joined.angle));
        const auto inside = concatenate(middle.drop_front().drop_back());
        const auto repeatedBody = concatenate({inside, merged});
        const auto prefix = repeated(
            {.body = repeatedBody, .copies = exact_.max(zero, exact_.sub(copies, one)), .loop = 0, .start = zero});
        center = choose(present(copies), concatenate({middle.front(), prefix, inside, middle.back()}), {});
      }
    }
    if (center.node == 0) {
      center = repeated({.body = concatenate(middle),
                         .copies = copies,
                         .loop = loop,
                         .start = range.first,
                         .fullRegister = range.fullRegister});
    }
  }
  if (conjugation == 0) {
    appendSequence(center);
    return;
  }
  const auto prefix = concatenate(body.take_front(conjugation));
  const auto suffix = concatenate(body.take_back(conjugation));
  appendSequence(concatenate({choose(nonempty, prefix, {}), center, choose(nonempty, suffix, {})}));
}

} // namespace marble::construct::declaration
