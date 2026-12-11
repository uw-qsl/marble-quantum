#include "Construct/CircuitPlacement.h"

#include "marble/math/RepeatedPhase.h"

#include <algorithm>

#include "Circuit/PassGates.h"
#include "Construct/Construction.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::construct::declaration {

// Explore only the ends of a join. A cursor leaves the interior of a repeat compressed and retains its position
// when a cancellation exposes another gate. Choices keep the remainder for each exact condition.
class Circuit::SequenceJoin {
  struct Piece {
    SequenceView view;
    std::size_t placement = 0;
  };
  struct Cursor {
    llvm::ArrayRef<SequenceView> prefix;
    llvm::SmallVector<Piece, 2> pending;
    bool fromBack;

    void pop() {
      if (pending.empty()) {
        prefix = prefix.drop_back();
      } else {
        pending.pop_back();
      }
    }
    [[nodiscard]] Piece next() const {
      if (!pending.empty()) {
        return pending.back();
      }
      return prefix.empty() ? Piece{} : Piece{.view = prefix.back()};
    }
  };

public:
  struct Remainder {
    std::size_t prefix;
    SequenceView suffix;
    friend bool operator==(const Remainder &, const Remainder &) = default;
  };

private:
  struct State {
    Cursor left, right;
    llvm::SmallDenseMap<std::uint32_t, bool> conditions{};
    std::optional<bool> withoutOutsideControls;
    bool reduced = false;
    std::optional<std::pair<SequenceView, SequenceView>> comparedPeriods;
  };
  struct Fork {
    State otherwise;
    SequenceCondition condition;
    std::optional<Remainder> result;
  };
  struct Binding {
    std::size_t outer;
    std::size_t loop;
    math::XId position;
  };

public:
  explicit SequenceJoin(Circuit &circuit)
      : circuit_(circuit), exact_(circuit.exact_), zero_(exact_.number(math::Rational(0))),
        one_(exact_.number(math::Rational(1))) {}

  Remainder run(llvm::ArrayRef<SequenceView> left, SequenceView right) {
    State state{.left = {.prefix = left, .fromBack = true}, .right = {.pending = {{.view = right}}, .fromBack = false}};
    llvm::SmallVector<Fork, 2> forks;
    const Remainder unchanged{.prefix = left.size(), .suffix = right};
    while (!exact_.context().meter_refused()) {
      if (const auto condition = reduce(state)) {
        auto &fork = forks.emplace_back(Fork{.otherwise = state, .condition = *condition});
        if (const auto *exact = std::get_if<math::XId>(&*condition)) {
          fork.otherwise.conditions.try_emplace(exact->value, false);
          state.conditions.try_emplace(exact->value, true);
        } else {
          fork.otherwise.withoutOutsideControls = false;
          state.withoutOutsideControls = true;
        }
        continue;
      }
      auto result = state.reduced ? remainder(state) : unchanged;
      for (;;) {
        if (forks.empty()) {
          return result;
        }
        auto &fork = forks.back();
        if (!fork.result) {
          fork.result = result;
          state = std::move(fork.otherwise);
          break;
        }
        if (*fork.result != result) {
          const auto common = std::min(fork.result->prefix, result.prefix);
          const auto tail = [&](Remainder branch) {
            auto parts = llvm::to_vector(left.slice(common, branch.prefix - common));
            parts.push_back(branch.suffix);
            return circuit_.concatenate(parts);
          };
          result = {.prefix = common, .suffix = circuit_.choose(fork.condition, tail(*fork.result), tail(result))};
        }
        forks.pop_back();
      }
    }
    return unchanged;
  }

private:
  [[nodiscard]] std::optional<bool> known(const SequenceCondition &question, const State &state) {
    const auto *exact = std::get_if<math::XId>(&question);
    if (!exact) {
      return state.withoutOutsideControls;
    }
    const auto condition = *exact;
    if (condition == zero_ || condition == one_) {
      return condition == one_;
    }
    if (const auto found = state.conditions.find(condition.value); found != state.conditions.end()) {
      return found->second;
    }
    if (const auto found = state.conditions.find(exact_.sub(one_, condition).value); found != state.conditions.end()) {
      return !found->second;
    }
    return std::nullopt;
  }

  std::size_t bind(std::size_t outer, std::size_t loop, math::XId position) {
    if (loop == 0) {
      return outer;
    }
    bindings_.push_back({.outer = outer, .loop = loop, .position = position});
    return bindings_.size() - 1;
  }

  std::optional<SequenceCondition> expose(Cursor &cursor, const State &state, bool openRepeat) {
    for (auto piece = cursor.next(); piece.view.node != 0; piece = cursor.next()) {
      const auto &node = circuit_.sequenceNodes_[piece.view.node];
      if (node.barrierPresent) {
        if (const auto isPresent = known(*node.barrierPresent, state)) {
          if (*isPresent) {
            break;
          }
          cursor.pop();
          continue;
        }
        return *node.barrierPresent;
      }
      const auto &contents = node.contents;
      const bool last = cursor.fromBack != piece.view.reversed;
      if (const auto *sequence = std::get_if<SequenceParts>(&contents); sequence && !sequence->parts.empty()) {
        cursor.pop();
        const auto push = [&](SequenceView part) {
          cursor.pending.push_back({.view = {.node = part.node, .reversed = part.reversed != piece.view.reversed},
                                    .placement = piece.placement});
        };
        if (last) {
          llvm::for_each(sequence->parts, push);
        } else {
          llvm::for_each(llvm::reverse(sequence->parts), push);
        }
      } else if (const auto *choice = std::get_if<SequenceChoice>(&contents)) {
        const auto selected = known(choice->condition, state);
        if (!selected) {
          return choice->condition;
        }
        cursor.pop();
        auto branch = *selected ? choice->yes : choice->no;
        if (branch.node != 0) {
          branch.reversed = branch.reversed != piece.view.reversed;
          cursor.pending.push_back({.view = branch, .placement = piece.placement});
        }
      } else if (const auto *repeated = std::get_if<SequenceRepeat>(&contents)) {
        if (!openRepeat) {
          break;
        }
        const auto repeat = *repeated;
        const bool controlDependent = circuit_.sequenceNodes_[repeat.body.node].controlDependent;
        const auto withoutOutside = known(WithoutOutsideControls{}, state);
        auto bodyPresent = circuit_.sequenceIsPresent(repeat.body, controlDependent && withoutOutside.value_or(false));
        if (controlDependent && !withoutOutside && bodyPresent != circuit_.sequenceIsPresent(repeat.body, true)) {
          return WithoutOutsideControls{};
        }
        const auto hasBody = known(bodyPresent, state);
        if (!hasBody) {
          return bodyPresent;
        }
        if (!*hasBody) {
          cursor.pop();
          continue;
        }
        const auto nonempty = circuit_.present(repeat.copies);
        const auto hasIteration = known(nonempty, state);
        if (!hasIteration) {
          return nonempty;
        }
        cursor.pop();
        if (*hasIteration) {
          const auto fewer = exact_.sub(repeat.copies, one_);
          const auto position = last ? exact_.add(repeat.start, fewer) : repeat.start;
          auto rest = circuit_.repeated({.body = repeat.body,
                                         .copies = fewer,
                                         .loop = repeat.loop,
                                         .start = last ? repeat.start : exact_.add(repeat.start, one_)});
          if (rest.node != 0) {
            rest.reversed = piece.view.reversed;
            cursor.pending.push_back({.view = rest, .placement = piece.placement});
          }
          auto body = repeat.body;
          body.reversed = body.reversed != piece.view.reversed;
          cursor.pending.push_back({.view = body, .placement = bind(piece.placement, repeat.loop, position)});
        }
      } else if (const auto *placement = std::get_if<SequencePlacement>(&contents)) {
        cursor.pop();
        auto body = placement->view;
        body.reversed = body.reversed != piece.view.reversed;
        cursor.pending.push_back(
            {.view = body, .placement = bind(piece.placement, placement->loop, placement->position)});
      } else {
        break;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] Instruction atEndpoint(const Instruction &instruction, std::size_t placement) const {
    const auto locate = [&](Qubit &qubit) {
      if (qubit.positionInRepeat_ != math::XId{})
        return;
      for (auto current = placement; current != 0; current = bindings_[current].outer) {
        if (bindings_[current].loop == qubit.loop_) {
          qubit.positionInRepeat_ = bindings_[current].position;
          qubit.loop_ = 0;
          break;
        }
      }
    };
    Instruction found = instruction;
    if (found.target) {
      locate(*found.target);
    }
    for (auto &control : found.controls) {
      locate(control.qubit);
    }
    return found;
  }

  bool cancelMatchingRepeats(State &state, Piece left, Piece right) {
    const auto *before = std::get_if<SequenceRepeat>(&circuit_.sequenceNodes_[left.view.node].contents);
    const auto *after = std::get_if<SequenceRepeat>(&circuit_.sequenceNodes_[right.view.node].contents);
    if (!before || !after || before->loop != 0 || after->loop != 0 || left.placement != right.placement) {
      return false;
    }
    auto leftBody = before->body;
    auto rightBody = after->body;
    leftBody.reversed = leftBody.reversed != left.view.reversed;
    rightBody.reversed = rightBody.reversed != right.view.reversed;
    if (!circuit_.areInverseWords(leftBody, rightBody)) {
      return false;
    }
    // Both powers contain the same inverse words. Subtract their multiplicities in one operation.
    auto prefix = *before;
    auto suffix = *after;
    const auto difference = exact_.sub(prefix.copies, suffix.copies);
    const auto leftLonger = exact_.positive(difference);
    prefix.copies = exact_.max(zero_, difference);
    suffix.copies = exact_.max(zero_, exact_.neg(difference));
    auto leftOver = circuit_.repeated(prefix);
    auto rightOver = circuit_.repeated(suffix);
    leftOver.reversed = leftOver.reversed != left.view.reversed;
    rightOver.reversed = rightOver.reversed != right.view.reversed;
    leftOver = circuit_.choose(leftLonger, leftOver, {});
    rightOver = circuit_.choose(leftLonger, {}, rightOver);
    state.left.pop();
    state.right.pop();
    if (leftOver.node != 0) {
      state.left.pending.push_back({.view = leftOver, .placement = left.placement});
    }
    if (rightOver.node != 0) {
      state.right.pending.push_back({.view = rightOver, .placement = right.placement});
    }
    state.reduced = true;
    return true;
  }

  struct Period {
    Piece power;
    SequenceRepeat repeat;
    std::size_t pendingParts;
    llvm::SmallVector<SequenceView, 4> word;
  };

  std::optional<Period> period(const Cursor &cursor) {
    auto pending = llvm::ArrayRef(cursor.pending);
    for (;;) {
      const Piece piece = !pending.empty()         ? pending.back()
                          : !cursor.prefix.empty() ? Piece{.view = cursor.prefix.back()}
                                                   : Piece{};
      if (piece.view.node == 0 || piece.placement != 0) {
        return std::nullopt;
      }
      const auto &contents = circuit_.sequenceNodes_[piece.view.node].contents;
      if (const auto *repeat = std::get_if<SequenceRepeat>(&contents)) {
        const auto *parts = std::get_if<SequenceParts>(&circuit_.sequenceNodes_[repeat->body.node].contents);
        const auto offset = cursor.pending.size() - pending.size();
        if (!parts || repeat->loop != 0 || offset >= parts->parts.size()) {
          return std::nullopt;
        }
        const bool reversed = piece.view.reversed != repeat->body.reversed;
        const auto size = parts->parts.size();
        Period result{.power = piece, .repeat = *repeat, .pendingParts = offset};
        for (std::size_t index = 0; index < size; ++index) {
          auto part = parts->parts[cursor.fromBack != reversed ? size - index - 1 : index];
          part.reversed = part.reversed != reversed;
          result.word.push_back(part);
        }
        // The exposed gates must be the last part of a copy of this period, in cursor order.
        for (std::size_t index = 0; index < offset; ++index) {
          if (cursor.pending[cursor.pending.size() - index - 1].view != result.word[size - offset + index]) {
            return std::nullopt;
          }
        }
        std::ranges::rotate(result.word, result.word.end() - offset);
        return result;
      }
      if (pending.empty() || !std::holds_alternative<Instruction>(contents)) {
        return std::nullopt;
      }
      pending = pending.drop_back();
    }
  }

  void subtractPeriods(Cursor &cursor, Period &period, math::XId copies) {
    const auto index = cursor.pending.size() - period.pendingParts;
    const auto remaining = exact_.max(zero_, exact_.sub(period.repeat.copies, copies));
    period.repeat.copies = remaining;
    auto view = circuit_.repeated(period.repeat);
    view.reversed = view.reversed != period.power.view.reversed;
    if (index != 0) {
      auto at = cursor.pending.begin() + index - 1;
      if (view.node == 0) {
        cursor.pending.erase(at);
      } else {
        at->view = view;
      }
    } else {
      cursor.prefix = cursor.prefix.drop_back();
      if (view.node != 0) {
        cursor.pending.insert(cursor.pending.begin(), Piece{.view = view});
      }
    }
  }

  bool cancelOffsetRepeats(State &state) {
    auto left = period(state.left);
    auto right = period(state.right);
    if (!left || !right || left->word.size() != right->word.size() ||
        (left->pendingParts == 0 && right->pendingParts == 0)) {
      return false;
    }
    const auto pair = std::pair(left->repeat.body, right->repeat.body);
    if (state.comparedPeriods == pair) {
      return false;
    }
    if (exact_.rational(left->repeat.copies) == math::Rational(0) ||
        exact_.rational(right->repeat.copies) == math::Rational(0)) {
      return false;
    }
    state.comparedPeriods = pair;
    for (const auto [a, b] : llvm::zip_equal(left->word, right->word)) {
      if (!circuit_.areInverseWords(a, b)) {
        return false;
      }
    }
    const auto copies =
        exact_.sub(left->repeat.copies, exact_.max(zero_, exact_.sub(left->repeat.copies, right->repeat.copies)));
    subtractPeriods(state.left, *left, copies);
    subtractPeriods(state.right, *right, copies);
    state.reduced = true;
    return true;
  }

  std::optional<SequenceCondition> reduce(State &state) {
    while (state.left.next().view.node != 0 && state.right.next().view.node != 0 && !exact_.context().meter_refused()) {
      const auto left = state.left.next();
      const auto right = state.right.next();
      if (left.view.node == right.view.node && left.view.reversed != right.view.reversed &&
          left.placement == right.placement && circuit_.sequenceNodes_[left.view.node].reversible) {
        state.left.pop();
        state.right.pop();
        state.reduced = true;
        continue;
      }
      if (cancelMatchingRepeats(state, left, right)) {
        continue;
      }
      bool cancelledRepeat = false;
      for (const bool openRepeat : {false, true}) {
        if (const auto condition = expose(state.left, state, openRepeat)) {
          return condition;
        }
        if (const auto condition = expose(state.right, state, openRepeat)) {
          return condition;
        }
        if (!openRepeat &&
            (cancelMatchingRepeats(state, state.left.next(), state.right.next()) || cancelOffsetRepeats(state))) {
          cancelledRepeat = true;
          break;
        }
      }
      if (cancelledRepeat) {
        continue;
      }
      const auto before = state.left.next();
      const auto after = state.right.next();
      const auto *leftGate = std::get_if<Instruction>(&circuit_.sequenceNodes_[before.view.node].contents);
      const auto *rightGate = std::get_if<Instruction>(&circuit_.sequenceNodes_[after.view.node].contents);
      if (!leftGate || !rightGate) {
        break;
      }
      const auto reduction = circuit::passes::reduceAdjacent(
          exact_, circuitKind(leftGate->gate, before.view.reversed), circuit_.angleOf(*leftGate, before.view.reversed),
          circuitKind(rightGate->gate, after.view.reversed), circuit_.angleOf(*rightGate, after.view.reversed));
      using circuit::passes::AdjacentAction;
      if (reduction.action == AdjacentAction::keep) {
        break;
      }
      auto first = atEndpoint(*leftGate, before.placement);
      auto second = atEndpoint(*rightGate, after.placement);
      if (first.cancelsOutsideControls != second.cancelsOutsideControls) {
        const auto without = known(WithoutOutsideControls{}, state);
        if (!without) {
          return WithoutOutsideControls{};
        }
        if (!*without) {
          break;
        }
        second.cancelsOutsideControls = first.cancelsOutsideControls;
      }
      const auto equal = circuit_.sameOperands(first, second);
      const auto same = known(equal, state);
      if (!same) {
        return equal;
      }
      if (!*same) {
        break;
      }
      state.left.pop();
      state.right.pop();
      state.reduced = true;
      if (reduction.action == AdjacentAction::mergePhase) {
        first.angle = reduction.angle;
        const auto nonidentity = math::phase_is_nonidentity(exact_, reduction.angle);
        const auto phase = circuit_.recordPhase(std::move(first), nonidentity);
        if (phase.node != 0) {
          state.right.pending.push_back({.view = phase});
        }
      }
    }
    return std::nullopt;
  }

  Remainder remainder(const State &state) {
    llvm::SmallVector<SequenceView, 4> parts;
    const auto retain = [&](const Piece &piece) {
      auto view = piece.view;
      for (auto at = piece.placement; at != 0; at = bindings_[at].outer) {
        view = circuit_.placed({.view = view, .loop = bindings_[at].loop, .position = bindings_[at].position});
      }
      parts.push_back(view);
    };
    llvm::for_each(state.left.pending, retain);
    llvm::for_each(llvm::reverse(state.right.pending), retain);
    return {.prefix = state.left.prefix.size(), .suffix = circuit_.concatenate(parts)};
  }

  Circuit &circuit_;
  math::ExactExprs &exact_;
  math::XId zero_, one_;
  llvm::SmallVector<Binding, 4> bindings_{{}};
};

void Circuit::appendSequence(SequenceView view) {
  if (view.node == 0) {
    return;
  }
  auto &pending = sequenceFrames_.back().pending;
  if (!pending.empty()) {
    const auto reduced = SequenceJoin(*this).run(pending, view);
    pending.resize(reduced.prefix);
    view = reduced.suffix;
  }
  if (view.node != 0) {
    pending.push_back(view);
  }
}

} // namespace marble::construct::declaration
