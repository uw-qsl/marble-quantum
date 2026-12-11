#include "Construct/CircuitPlacement.h"

#include "Circuit/PassGates.h"

namespace marble::construct::declaration {

Circuit::SequenceView Circuit::expandConjunction(const Instruction &instruction) {
  llvm::SmallVector<SequenceView> word;
  const auto combine = [&](QubitEquals first, QubitEquals second) {
    const auto id = static_cast<unsigned>(registers_.size());
    registers_.push_back({.width = integer(1), .temporary = true});
    word.push_back(recordLifetime({.registerId = id, .opens = true}));
    const auto temporary = Qubit(*this, id, 0);
    word.push_back(recordGate(
        {.gate = Gate::computeAnd, .target = temporary, .controls = {first, second}, .cancelsOutsideControls = true}));
    return temporary == 1;
  };
  const auto controls = llvm::ArrayRef(instruction.controls);
  const auto outer = controls.drop_back(2);
  auto predicate = outer.front();
  for (const auto &control : outer.drop_front()) {
    predicate = combine(predicate, control);
  }
  const auto own = combine(controls[controls.size() - 2], controls.back());
  auto final = instruction;
  final.controls = {own, predicate};
  word.push_back(recordGate(std::move(final)));
  return concatenate(word);
}

Circuit::SequenceView Circuit::reduceControlSpans(llvm::ArrayRef<SequenceView> parts) {
  llvm::SmallVector<SequenceView> word;
  while (!parts.empty()) {
    const auto getGate = [&](SequenceView view) -> const Instruction * {
      const auto *gate = std::get_if<Instruction>(&sequenceNodes_[view.node].contents);
      if (!gate || gate->controls.empty() || !gate->controlSlices.empty() ||
          !circuit::passes::ordinary(circuitKind(gate->gate, view.reversed)) || !gate->target ||
          llvm::any_of(gate->controls, [&](const QubitEquals &control) {
            // Without a placement proof, two positions in one register might alias.
            return control.qubit.register_ == gate->target->register_ || control.qubit.loop_ != 0;
          })) {
        return nullptr;
      }
      return gate;
    };
    const auto *first = getGate(parts.front());
    if (!first) {
      word.push_back(parts.front());
      parts = parts.drop_front();
      continue;
    }
    auto key = *first;
    key.target.reset();
    const auto tail = parts.drop_front();
    const auto end = std::ranges::find_if(tail, [&](SequenceView view) {
      const auto *gate = getGate(view);
      if (!gate) {
        return true;
      }
      auto other = *gate;
      other.target.reset();
      return sameOperands(key, other) != integer(1);
    });
    auto run = parts.take_front(static_cast<std::size_t>(end - parts.begin()));
    parts = parts.drop_front(run.size());
    if (run.size() >= 3) {
      const auto &last = *getGate(run.back());
      const auto reduced = circuit::passes::reduceAdjacent(
          exact_, circuitKind(first->gate, run.front().reversed), angleOf(*first, run.front().reversed),
          circuitKind(last.gate, run.back().reversed), angleOf(last, run.back().reversed));
      if (reduced.action == circuit::passes::AdjacentAction::cancel && sameOperands(*first, last) == integer(1)) {
        auto outside = *first;
        auto undo = last;
        outside.controls.clear();
        undo.controls.clear();
        const auto before = recordGate(std::move(outside));
        const auto after = recordGate(std::move(undo));
        word.push_back({.node = before.node, .reversed = run.front().reversed});
        llvm::append_range(word, run.drop_front().drop_back());
        word.push_back({.node = after.node, .reversed = run.back().reversed});
        continue;
      }
    }
    if (run.size() < 2 || key.controls.size() < 2 || !key.cancelsOutsideControls) {
      llvm::append_range(word, run);
      continue;
    }
    // Both the price and emitter see this workspace exactly once. Every gate in the run
    // reads the same literals and every target is separate from their registers.
    llvm::SmallVector<SequenceView> compute;
    llvm::SmallVector<unsigned> registers;
    auto predicate = key.controls.front();
    for (const auto &control : llvm::ArrayRef(key.controls).drop_front()) {
      const auto id = static_cast<unsigned>(registers_.size());
      registers_.push_back({.width = integer(1), .temporary = true});
      registers.push_back(id);
      word.push_back(recordLifetime({.registerId = id, .opens = true}));
      const auto wire = Qubit(*this, id, 0);
      compute.push_back(recordGate({.gate = Gate::computeAnd,
                                    .target = wire,
                                    .controls = {predicate, control},
                                    .cancelsOutsideControls = true}));
      word.push_back(compute.back());
      predicate = wire == 1;
    }
    for (const auto view : run) {
      auto gate = std::get<Instruction>(sequenceNodes_[view.node].contents);
      gate.controls = {predicate};
      const auto scoped = recordGate(std::move(gate));
      word.push_back({.node = scoped.node, .reversed = view.reversed});
    }
    for (std::size_t index = compute.size(); index-- > 0;) {
      word.push_back({.node = compute[index].node, .reversed = true});
      word.push_back(recordLifetime({.registerId = registers[index], .opens = false}));
    }
  }
  return concatenate(word);
}

Circuit::SequenceView Circuit::reduceLocalControls(SequenceView root) {
  const auto originalSize = sequenceNodes_.size();
  llvm::SmallVector<std::array<bool, 2>> reachable(originalSize);
  reachable[root.node][root.reversed] = true;
  const auto visitChildren = [](const SequenceNode &node, auto &&visit) {
    if (const auto *sequence = std::get_if<SequenceParts>(&node.contents)) {
      llvm::for_each(sequence->parts, std::forward<decltype(visit)>(visit));
    } else if (const auto *choice = std::get_if<SequenceChoice>(&node.contents)) {
      visit(choice->yes);
      visit(choice->no);
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&node.contents)) {
      visit(repeat->body);
    } else if (const auto *placement = std::get_if<SequencePlacement>(&node.contents)) {
      visit(placement->view);
    }
  };
  for (std::size_t index = originalSize; index-- > 1;) {
    for (const bool reversed : {false, true}) {
      if (reachable[index][reversed]) {
        visitChildren(sequenceNodes_[index],
                      [&](SequenceView child) { reachable[child.node][child.reversed != reversed] = true; });
      }
    }
  }

  llvm::SmallVector<SequenceView> replacements(originalSize);
  const auto replace = [&](SequenceView view) {
    const auto replacement = replacements[view.node];
    return SequenceView{.node = replacement.node, .reversed = replacement.reversed != view.reversed};
  };
  for (std::size_t index = 1; index < originalSize; ++index) {
    auto &replacement = replacements[index];
    replacement = {.node = index};
    if (!reachable[index][false] && !reachable[index][true]) {
      continue;
    }
    const auto &node = sequenceNodes_[index];
    const auto *gate = std::get_if<Instruction>(&node.contents);
    if (gate && gate->gate == Gate::computeAnd && gate->cancelsOutsideControls && gate->controls.size() > 2 &&
        reachable[index][false] && reachable[index][true]) {
      const auto captured = *gate;
      replacement = expandConjunction(captured);
    } else if (const auto *sequence = std::get_if<SequenceParts>(&node.contents)) {
      const auto parts = llvm::map_to_vector(sequence->parts, replace);
      replacement = reduceControlSpans(parts);
    } else {
      const auto replaceChild = [&](SequenceView child) { return replace(child) != child; };
      bool changed = false;
      visitChildren(node, [&](SequenceView child) { changed |= replaceChild(child); });
      if (changed) {
        auto translated = node;
        if (auto *choice = std::get_if<SequenceChoice>(&translated.contents)) {
          choice->yes = replace(choice->yes);
          choice->no = replace(choice->no);
        } else if (auto *repeat = std::get_if<SequenceRepeat>(&translated.contents)) {
          repeat->body = replace(repeat->body);
        } else if (auto *placement = std::get_if<SequencePlacement>(&translated.contents)) {
          placement->view = replace(placement->view);
        }
        replacement = {.node = sequenceNodes_.size()};
        sequenceNodes_.push_back(std::move(translated));
      }
    }
  }
  return replace(root);
}

} // namespace marble::construct::declaration
