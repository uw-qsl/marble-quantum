#include "ExactSelection.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {

void TargetPricing::noteCycleClass(const Realization &realization, saturate::ClassId cls) {
  auto &classes = cycleClasses_[realization.serial.value];
  if (!llvm::is_contained(classes, cls)) {
    classes.push_back(cls);
  }
}

std::optional<math::XId> TargetPricing::resolvedAlpha(const Realization &realization) {
  const auto alpha = selector_.alphaAt(realization, target_);
  if (!alpha) {
    return std::nullopt;
  }
  const auto value = valuation_.resolve(exact(), *alpha);
  return exact().reads_found(value) ? std::nullopt : std::optional(value);
}

std::optional<math::XId> TargetPricing::replaceOperandAlpha(const Realization &parent, std::size_t operand,
                                                            math::XId replacement) {
  llvm::SmallVector<math::XId, 2> alphas;
  for (const auto [position, part] : llvm::enumerate(parent.parts)) {
    const auto alpha = position == operand ? std::optional(replacement) : resolvedAlpha(*part);
    if (!alpha) {
      return std::nullopt;
    }
    alphas.push_back(*alpha);
  }
  PriceReadings readings;
  const auto result = selector_.composePrice(parent, target_, 0, 0, {.alphas = llvm::ArrayRef(alphas)}, &readings);
  if (!result) {
    return std::nullopt;
  }
  return result->alpha;
}

void TargetPricing::reportCycle(llvm::ArrayRef<Label> frontier, const Label &published,
                                compiler::ExactSelectionTarget &out) {
  auto &x = exact();
  const math::MeterScope proof(x.context(), math::ScopeKind::decision, x.context().budget().decision_steps);
  const auto zero = x.number(math::Rational(0));
  const auto one = x.number(math::Rational(1));
  const auto lower = certifiedLower_.value_or(zero);
  if (published.price.alphaIsOpen || compare(published.price.alpha, lower) == 0) {
    return;
  }

  struct Frame {
    const Realization *choice;
    std::optional<math::XId> alphaGain;
    std::size_t next = 0;
    std::size_t activeAncestors = 0;
  };
  // A turn improves only below every α held. The published label is compared first: a turn below it is below each
  // label proved no smaller than it, so only the others are compared again.
  llvm::SmallVector<const Label *> notProvedNoSmaller;
  for (const auto &held : frontier) {
    ++work_.cycleComparisons;
    if (!(comparePrices(held.price, published.price, Coordinate::alpha) >= 0)) {
      notProvedNoSmaller.push_back(&held);
    }
  }
  bool undecided = false;
  for (const auto &seed : frontier) {
    llvm::SmallVector<Frame> path{{.choice = seed.realization.get(), .alphaGain = one}};
    llvm::DenseMap<std::uint32_t, llvm::SmallVector<std::size_t, 1>> ancestors;
    // Intern the ancestor sequence at cycle classes only. A path through
    // ordinary operations changes the gain but adds no substitution witness.
    llvm::DenseMap<std::pair<std::size_t, std::uint64_t>, std::size_t> contexts;
    llvm::DenseSet<std::tuple<std::uint64_t, std::size_t, std::uint32_t>> visited;

    while (!path.empty()) {
      auto &[choice, alphaGain, next, activeAncestors] = path.back();
      const auto position = path.size() - 1;
      const auto classes = cycleClasses_.find(choice->serial.value);
      if (next == 0) {
        if (!x.context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds")) {
          break;
        }
        if (classes != cycleClasses_.end()) {
          for (const auto cls : classes->second) {
            auto &occurrences = ancestors[cls.value];
            if (!occurrences.empty()) {
              // Both occurrences are complete encodings of the same class. Re-use the
              // intervening operations with the upper occurrence as their new input.
              const auto upper = resolvedAlpha(*path[occurrences.back()].choice);
              const auto actual = resolvedAlpha(*choice);
              const auto target =
                  actual && upper && alphaGain && !seed.price.alphaIsOpen
                      ? std::optional(x.add(seed.price.alpha, x.mul_open(*alphaGain, x.sub(*upper, *actual))))
                      : std::nullopt;
              if (!target) {
                undecided = true;
              } else {
                const Price repeated{.alpha = *target};
                ++work_.cycleComparisons;
                const auto belowPublished = comparePrices(repeated, published.price, Coordinate::alpha);
                bool canImprove = belowPublished < 0 || belowPublished == std::partial_ordering::unordered;
                bool comparisonOpen = belowPublished == std::partial_ordering::unordered;
                const auto compareWith = [&](const Label &held) {
                  ++work_.cycleComparisons;
                  const auto order = comparePrices(repeated, held.price, Coordinate::alpha);
                  canImprove &= order < 0 || order == std::partial_ordering::unordered;
                  comparisonOpen |= order == std::partial_ordering::unordered;
                  return canImprove;
                };
                if (belowPublished < 0) {
                  for (const Label *held : notProvedNoSmaller) {
                    if (!compareWith(*held)) {
                      break;
                    }
                  }
                } else if (comparisonOpen && !undecided) {
                  // Open against the published label: every label is compared until one rules the turn out. Once the
                  // report is undecided, another open turn changes nothing.
                  for (const auto &held : frontier) {
                    if (!compareWith(held)) {
                      break;
                    }
                  }
                }
                if (canImprove && !comparisonOpen) {
                  out.alphaInterval = compiler::ExactSelectionAlphaInterval{
                      .lower = x.text(lower),
                      .upper = x.text(published.price.alpha),
                      .message = "Least α not reached by the search space. One more turn of a reachable "
                                 "cycle gives a smaller α. The search bound is fixed. Use the published circuit "
                                 "with its reported α."};
                  return;
                }
                undecided |= canImprove && comparisonOpen;
              }
            }
            occurrences.push_back(position);
          }
        }
        const auto reading = std::tuple(choice->serial.value, activeAncestors, alphaGain.value_or(math::XId{}).value);
        // These ordinary operations all allow substitution of an equal matrix.
        if (choice->op == Op::blocks || choice->op == Op::coupled || !visited.insert(reading).second) {
          next = choice->parts.size();
        } else if (classes != cycleClasses_.end()) {
          activeAncestors =
              contexts.try_emplace({activeAncestors, choice->serial.value}, contexts.size() + 1).first->second;
        }
      }
      if (next < choice->parts.size()) {
        const auto operand = next++;
        const auto *part = choice->parts[operand].get();
        std::optional<math::XId> gain;
        if (alphaGain) {
          // On ordinary operations, target alpha is affine in any one occurrence
          // with its siblings held fixed. Two evaluations give its coefficient.
          const auto atZero = replaceOperandAlpha(*choice, operand, zero);
          const auto atOne = replaceOperandAlpha(*choice, operand, one);
          if (atZero && atOne) {
            gain = x.mul_open(*alphaGain, x.sub(*atOne, *atZero));
          }
        }
        if (!gain || x.is_zero(*gain) != math::Truth::yes) {
          path.push_back({.choice = part, .alphaGain = gain, .activeAncestors = activeAncestors});
        }
      } else {
        if (classes != cycleClasses_.end()) {
          for (const auto cls : classes->second) {
            ancestors[cls.value].pop_back();
          }
        }
        path.pop_back();
      }
    }
  }
  if (undecided) {
    out.alphaInterval = compiler::ExactSelectionAlphaInterval{
        .lower = x.text(lower),
        .upper = x.text(published.price.alpha),
        .message = "Whether one more turn of a reachable cycle gives a smaller α is undecided. "
                   "Use the published circuit with its reported α."};
  }
}

} // namespace marble::select::exact_selection
