#include "Construct/CircuitPlacement.h"

#include "Construct/Registers.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::declaration {
void Circuit::beginSequenceFrame() { sequenceFrames_.emplace_back(); }

Circuit::SequenceView Circuit::endSequenceFrame() { return concatenate(sequenceFrames_.pop_back_val().pending); }

Circuit::SequenceView Circuit::concatenate(llvm::ArrayRef<SequenceView> parts) {
  if (parts.empty()) {
    return {};
  }
  if (parts.size() == 1) {
    return parts.front();
  }
  bool mayBeEmpty = true;
  SequenceParts sequence;
  bool reversible = true;
  bool lifetimeOnly = true;
  bool controlDependent = false;
  for (const auto view : parts) {
    if (view.node == 0) {
      continue;
    }
    const auto &node = sequenceNodes_[view.node];
    mayBeEmpty = mayBeEmpty && node.mayBeEmpty;
    sequence.parts.push_back(view);
    reversible = reversible && node.reversible;
    lifetimeOnly = lifetimeOnly && node.lifetimeOnly;
    controlDependent = controlDependent || node.controlDependent;
  }
  if (sequence.parts.empty()) {
    return {};
  }
  if (sequence.parts.size() == 1) {
    return sequence.parts.front();
  }
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = std::move(sequence),
                            .mayBeEmpty = mayBeEmpty,
                            .reversible = reversible,
                            .lifetimeOnly = lifetimeOnly,
                            .controlDependent = controlDependent});
  return view;
}

Circuit::SequenceView Circuit::recordGate(Instruction instruction) {
  if (instruction.target) {
    instruction.target->circuit_ = nullptr;
  }
  for (auto &control : instruction.controls) {
    control.qubit.circuit_ = nullptr;
  }
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = std::move(instruction)});
  return view;
}

Circuit::SequenceView Circuit::recordPhase(Instruction phase, std::optional<math::XId> presence) {
  phase.phasePresenceUnproved = !presence;
  const auto gate = recordGate(std::move(phase));
  return presence ? choose(*presence, gate, {}) : gate;
}

math::XId Circuit::present(math::XId count) {
  // Taking the absolute value gives the same predicate as equality with a gate's endpoint at position zero.
  return exact_.positive(exact_.abs(count));
}

Circuit::SequenceView Circuit::choose(const SequenceCondition &condition, SequenceView yes, SequenceView no) {
  const auto one = integer(1);
  const auto zero = integer(0);
  const auto *exact = std::get_if<math::XId>(&condition);
  if (yes == no || (exact && *exact == zero)) {
    return no;
  }
  if (exact && *exact == one) {
    return yes;
  }
  const auto &then = sequenceNodes_[yes.node];
  const auto &otherwise = sequenceNodes_[no.node];
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = SequenceChoice{.condition = condition, .yes = yes, .no = no},
                            .mayBeEmpty = then.mayBeEmpty || otherwise.mayBeEmpty,
                            .reversible = then.reversible && otherwise.reversible,
                            .lifetimeOnly = then.lifetimeOnly && otherwise.lifetimeOnly,
                            .controlDependent = !exact || then.controlDependent || otherwise.controlDependent});
  return view;
}

Circuit::SequenceView Circuit::repeated(SequenceRepeat repeat) {
  if (repeat.body.node == 0 || repeat.copies == integer(0)) {
    return {};
  }
  if (repeat.copies == integer(1)) {
    return placed({.view = repeat.body, .loop = repeat.loop, .position = repeat.start});
  }
  // A repeat without a qubit position binding applies the same word each time. Combining two such powers
  // keeps one iteration cursor even when the declaration nests many ranges of the same or unrelated sizes.
  const auto *inner = std::get_if<SequenceRepeat>(&sequenceNodes_[repeat.body.node].contents);
  if (repeat.loop == 0 && inner && inner->loop == 0) {
    repeat.copies = multiplyUnlessOne(exact_, repeat.copies, inner->copies);
    repeat.body = {.node = inner->body.node, .reversed = inner->body.reversed != repeat.body.reversed};
  }
  const auto &body = sequenceNodes_[repeat.body.node];
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = repeat,
                            .mayBeEmpty = body.mayBeEmpty || !exact_.rational(repeat.copies),
                            .reversible = body.reversible,
                            .lifetimeOnly = body.lifetimeOnly,
                            .controlDependent = body.controlDependent});
  return view;
}

Circuit::SequenceView Circuit::placed(SequencePlacement placement) {
  if (placement.loop == 0 || placement.view.node == 0) {
    return placement.view;
  }
  const auto &body = sequenceNodes_[placement.view.node];
  const SequenceView view{.node = sequenceNodes_.size()};
  sequenceNodes_.push_back({.contents = placement,
                            .mayBeEmpty = body.mayBeEmpty,
                            .reversible = body.reversible,
                            .lifetimeOnly = body.lifetimeOnly,
                            .controlDependent = body.controlDependent});
  return view;
}

math::XId Circuit::sequenceIsPresent(SequenceView view, bool withoutOutsideControls) {
  auto &memo = sequencePresence_[withoutOutsideControls];
  const auto one = integer(1);
  const auto zero = integer(0);
  using Frame = TraversalFrame<std::size_t, math::XId>;
  return Frame::run(view.node, [&](std::size_t index) -> Frame {
    if (index == 0) {
      co_return zero;
    }
    const auto &node = sequenceNodes_[index];
    if (node.barrierPresent) {
      co_return *node.barrierPresent;
    }
    if (!node.mayBeEmpty) {
      co_return one;
    }
    if (const auto found = memo.find(index); found != memo.end()) {
      co_return found->second;
    }
    auto nonempty = zero;
    if (const auto *sequence = std::get_if<SequenceParts>(&node.contents)) {
      for (const auto part : sequence->parts) {
        const auto hasPart = co_await part.node;
        nonempty = exact_.max(nonempty, hasPart);
      }
    } else if (const auto *choice = std::get_if<SequenceChoice>(&node.contents)) {
      if (const auto *exact = std::get_if<math::XId>(&choice->condition)) {
        const auto yes = co_await choice->yes.node;
        const auto no = co_await choice->no.node;
        nonempty = exact_.add(exact_.mul(*exact, yes), exact_.mul(exact_.sub(one, *exact), no));
      } else {
        nonempty = co_await (withoutOutsideControls ? choice->yes.node : choice->no.node);
      }
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&node.contents)) {
      const auto body = co_await repeat->body.node;
      nonempty = exact_.mul(present(repeat->copies), body);
    } else if (const auto *placement = std::get_if<SequencePlacement>(&node.contents)) {
      nonempty = co_await placement->view.node;
    }
    memo.try_emplace(index, nonempty);
    co_return nonempty;
  });
}

bool Circuit::countSequences() {
  const auto root = root_.value_or(SequenceView{});
  if (!sequenceNodes_[root.node].controlDependent) {
    return countSequenceAt(root, false);
  }
  const auto count = [&](bool without) {
    const auto first = inventory_.groups.size();
    if (!countSequenceAt(root, without)) {
      return false;
    }
    for (auto &group : llvm::MutableArrayRef(inventory_.groups).drop_front(first)) {
      group.occurs = without ? select::GatePresence::withoutOutsideControls : select::GatePresence::withOutsideControls;
    }
    return true;
  };
  return count(false) && count(true);
}

void Circuit::countStorage(SequenceView root) {
  const auto zero = integer(0);
  const auto one = integer(1);
  struct StorageEffect {
    math::XId change;
    math::XId peak;
    math::XId kept;
  };
  const StorageEffect empty{.change = zero, .peak = zero, .kept = zero};
  using Frame = TraversalFrame<SequenceView, StorageEffect>;
  llvm::SmallVector<std::array<std::optional<StorageEffect>, 2>> computed(sequenceNodes_.size());
  const auto result = Frame::run(root, [&](SequenceView view) -> Frame {
    auto &cached = computed[view.node][view.reversed];
    if (cached) {
      co_return *cached;
    }
    auto effect = empty;
    const auto at = [&](SequenceView part) {
      part.reversed = part.reversed != view.reversed;
      return part;
    };
    const auto follow = [&](const StorageEffect &next) {
      effect.peak = exact_.max(effect.peak, exact_.add(effect.change, next.peak));
      effect.change = exact_.add(effect.change, next.change);
      effect.kept = exact_.add(effect.kept, next.kept);
    };
    const auto &contents = sequenceNodes_[view.node].contents;
    if (const auto *lifetime = std::get_if<RegisterLifetime>(&contents)) {
      const auto &reg = registers_[lifetime->registerId];
      if (reg.temporary) {
        const bool opens = lifetime->opens != view.reversed;
        effect.change = opens ? reg.width : exact_.neg(reg.width);
        effect.peak = opens ? reg.width : zero;
      } else if (!view.reversed) {
        effect.kept = reg.width;
      }
    } else if (const auto *gate = std::get_if<Instruction>(&contents); gate && !gate->controlSlices.empty()) {
      effect.peak = controlWorkspace(*gate);
    } else if (const auto *projection = std::get_if<Projection>(&contents)) {
      effect.kept = projection->kept;
      effect.peak = projection->scratch;
    } else if (const auto *rotations = std::get_if<ThresholdRotations>(&contents)) {
      effect.kept = one;
      effect.peak = rotations->scratch;
    } else if (const auto *predicate = std::get_if<PredicateProjection>(&contents)) {
      effect.kept = predicate->price.ancillas;
      effect.peak = predicate->price.temporaries;
    } else if (const auto *sequence = std::get_if<SequenceParts>(&contents)) {
      for (std::size_t index = 0; index < sequence->parts.size(); ++index) {
        const auto part = view.reversed ? sequence->parts.size() - index - 1 : index;
        follow(co_await at(sequence->parts[part]));
      }
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&contents)) {
      const auto body = co_await at(repeat->body);
      effect = body;
      if (body.change != zero) {
        // A repeat's forward computation may hold workspace through a later inverse repeat.
        const auto preceding = exact_.max(zero, exact_.sub(repeat->copies, one));
        const auto extra = exact_.max(zero, exact_.mul(preceding, body.change));
        effect.change = exact_.mul(body.change, repeat->copies);
        effect.peak = exact_.add(body.peak, extra);
      }
      effect.peak = exact_.mul(present(repeat->copies), effect.peak);
      effect.kept = multiplyUnlessOne(exact_, repeat->copies, body.kept);
    } else if (const auto *placement = std::get_if<SequencePlacement>(&contents)) {
      effect = co_await at(placement->view);
    } else if (const auto *choice = std::get_if<SequenceChoice>(&contents)) {
      const auto yes = co_await at(choice->yes);
      if (const auto *question = std::get_if<math::XId>(&choice->condition)) {
        const auto no = co_await at(choice->no);
        const auto either = [&](math::XId left, math::XId right) {
          return left == right ? left
                               : exact_.add(exact_.mul(*question, left), exact_.mul(exact_.sub(one, *question), right));
        };
        effect = {.change = either(yes.change, no.change),
                  .peak = either(yes.peak, no.peak),
                  .kept = either(yes.kept, no.kept)};
      } else {
        // The outside-control choice removes or keeps gates only.
        effect = yes;
      }
    }
    cached = effect;
    co_return effect;
  });
  inventory_.ancillas = result.kept;
  inventory_.temporaries = result.peak;
}

bool Circuit::countSequenceAt(SequenceView root, bool withoutOutsideControls) {
  using CopiesByDirection = std::array<std::optional<math::XId>, 2>;
  llvm::SmallVector<CopiesByDirection> weights(sequenceNodes_.size());
  weights[root.node][root.reversed] = integer(1);
  // A sequence only refers to earlier entries. Sum every use before reading its contents, including repeated
  // references from enclosing computations and their inverses.
  for (std::size_t index = sequenceNodes_.size(); index-- > 1;) {
    const auto propagate = [&](SequenceView view, math::XId copies) {
      for (const bool reversed : {false, true}) {
        if (const auto parent = weights[index][reversed]) {
          const auto count = multiplyUnlessOne(exact_, *parent, copies);
          auto &total = weights[view.node][reversed != view.reversed];
          total = total ? exact_.butterfly(*total, count, false) : count;
        }
      }
    };
    const auto &contents = sequenceNodes_[index].contents;
    if (const auto *sequence = std::get_if<SequenceParts>(&contents)) {
      for (const auto &part : sequence->parts) {
        propagate(part, integer(1));
      }
    } else if (const auto *choice = std::get_if<SequenceChoice>(&contents)) {
      if (const auto *exact = std::get_if<math::XId>(&choice->condition)) {
        propagate(choice->yes, *exact);
        propagate(choice->no, exact_.sub(integer(1), *exact));
      } else {
        propagate(withoutOutsideControls ? choice->yes : choice->no, integer(1));
      }
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&contents)) {
      propagate(repeat->body, repeat->copies);
    } else if (const auto *placement = std::get_if<SequencePlacement>(&contents)) {
      propagate(placement->view, integer(1));
    }
  }
  const auto count = [&](std::size_t index, bool reversed) {
    const auto copies = weights[index][reversed];
    if (!copies || *copies == integer(0)) {
      return true;
    }
    const auto &node = sequenceNodes_[index];
    if (const auto *instruction = std::get_if<Instruction>(&node.contents)) {
      if (instruction->phasePresenceUnproved) {
        return false;
      }
      countGate(*instruction, *copies, reversed);
    } else if (const auto *projection = std::get_if<Projection>(&node.contents)) {
      if (projection->priceNeedsPlacement || projection->alias) {
        needsBindings_ = true;
        return false;
      }
      countProjection(*projection, *copies, withoutOutsideControls);
    } else if (const auto *rotations = std::get_if<ThresholdRotations>(&node.contents)) {
      countThresholdRotations(*rotations, *copies);
    } else if (const auto *predicate = std::get_if<PredicateProjection>(&node.contents)) {
      countPredicateProjection(*predicate, *copies);
    }
    return true;
  };
  for (std::size_t index = 1; index < sequenceNodes_.size(); ++index) {
    if (!count(index, false)) {
      return false;
    }
  }
  for (std::size_t index = sequenceNodes_.size(); index-- > 1;) {
    if (!count(index, true)) {
      return false;
    }
  }
  return true;
}

math::XId Circuit::controlSliceWidth(const Instruction &instruction) {
  auto width = integer(0);
  for (const auto &slice : instruction.controlSlices)
    width = exact_.add(width, slice.width);
  return width;
}

math::XId Circuit::controlWorkspace(const Instruction &instruction) {
  return exact_.max(integer(0), exact_.sub(controlSliceWidth(instruction), integer(1)));
}

void Circuit::countGate(const Instruction &instruction, math::XId copies, bool reversed) {
  select::GateKind kind = select::GateKind::x;
  auto ownControls = static_cast<unsigned>(instruction.controls.size());
  unsigned controlsInForce = 0;
  switch (instruction.gate) {
  case Gate::x:
    break;
  case Gate::z:
    kind = select::GateKind::z;
    break;
  case Gate::h:
    kind = select::GateKind::h;
    break;
  case Gate::ry:
  case Gate::rz:
    kind = select::GateKind::ry;
    break;
  case Gate::gphase:
    kind = select::GateKind::gphase;
    break;
  case Gate::computeAnd:
  case Gate::uncomputeAnd:
    kind = (instruction.gate == Gate::computeAnd) != reversed ? select::GateKind::computeAnd
                                                              : select::GateKind::uncomputeAnd;
    controlsInForce = ownControls - 2;
    ownControls = 0;
    break;
  }
  const bool negate = reversed != (transpose_ && instruction.gate != Gate::ry);
  select::GateGroup group{.kind = kind,
                          .controls = ownControls,
                          .inForce = controlsInForce,
                          .angle = negate ? instruction.angle.transform([&](math::XId a) { return exact_.neg(a); })
                                          : instruction.angle,
                          .count = copies,
                          .cancels = instruction.cancelsOutsideControls};
  if (instruction.controlSlices.empty()) {
    select::append(exact_, inventory_, group);
    return;
  }
  const auto withRegisterControl = exact_.positive_on_domain(controlSliceWidth(instruction));
  select::append(exact_, inventory_,
                 {.kind = select::GateKind::andGate,
                  .count = multiplyUnlessOne(exact_, copies, controlWorkspace(instruction)),
                  .cancels = instruction.cancelsOutsideControls});
  group.count = multiplyUnlessOne(exact_, copies, exact_.sub(integer(1), withRegisterControl));
  select::append(exact_, inventory_, group);
  ++group.controls;
  group.count = multiplyUnlessOne(exact_, copies, withRegisterControl);
  select::append(exact_, inventory_, group);
}

} // namespace marble::construct::declaration
