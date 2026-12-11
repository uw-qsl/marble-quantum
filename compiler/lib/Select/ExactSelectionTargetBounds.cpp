#include "ExactSelectionTargetBounds.h"

#include "llvm/ADT/STLExtras.h"

#include <algorithm>

namespace marble::select::exact_selection {
namespace {

using Bound = std::optional<math::Dyadic>;

// The precision of the estimates' sums and products, each rounded down: a lower bound stays one.
constexpr long kEstimateBits = 64;

Bound plus(const Bound &a, const Bound &b) {
  return a && b ? Bound(math::Dyadic::sum(*a, *b, kEstimateBits, math::Dyadic::Round::down)) : std::nullopt;
}
Bound times(const Bound &a, const Bound &b) {
  return a && b ? Bound(math::Dyadic::product(*a, *b, kEstimateBits, math::Dyadic::Round::down)) : std::nullopt;
}
// The smaller and the larger of what is so far and what is added: none stays none, and an added none leaves the
// bound so far as it is.
Bound least(const Bound &soFar, const Bound &added) { return soFar && added ? Bound(std::min(*soFar, *added)) : soFar; }
Bound greatest(const Bound &soFar, const Bound &added) {
  return soFar && added ? Bound(std::max(*soFar, *added)) : soFar;
}

} // namespace

bool TargetCompletionBounds::spendStep() {
  return prices_.exact().context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds").has_value();
}

void TargetCompletionBounds::begin(std::size_t requests, bool enabled, bool fewestGates) {
  fewestGates_ = fewestGates;
  haveWitnesses_ = false;
  estimates_.clear();
  completed_.clear();
  if (enabled) {
    estimates_.resize(requests);
    estimates_.front() = Estimate{};
    completed_.resize(requests);
    auto &exact = prices_.exact();
    completed_.front() =
        Completion{.multiplier = exact.number(math::Rational(1)), .other = {.alpha = exact.number(math::Rational(0))}};
  }
}

Bound TargetCompletionBounds::alphaFloor(math::XId value) {
  const auto bounds = prices_.boundsOf(value);
  return bounds ? Bound(bounds->first) : std::nullopt;
}

Bound TargetCompletionBounds::countFloor(const math::OpenInteger &count) { return countPlace(prices_.exact(), count); }

void TargetCompletionBounds::recordWitnesses(const OptionRequest &root) {
  haveWitnesses_ = !estimates_.empty() && !root.index->empty();
}

void TargetCompletionBounds::addUse(llvm::ArrayRef<OptionRequest> requests, RequestId child, const UseSource &source) {
  if (!haveWitnesses_ || source.parent >= estimates_.size() || !estimates_[source.parent] || !spendStep()) {
    return;
  }
  if (child >= estimates_.size()) {
    estimates_.resize(requests.size());
    completed_.resize(requests.size());
  }
  auto estimate = *estimates_[source.parent];
  const auto &node = plan_.stages[requests[source.parent].stage];
  if (!source.bypass && source.sibling) {
    const auto &other = *requests[*source.sibling].floor;
    const Bound alpha = alphaFloor(other.alpha);
    if (node.op == Op::add) {
      estimate.alpha = plus(estimate.alpha, times(estimate.multiplier, alpha));
      estimate.ancillas = plus(estimate.ancillas, math::Dyadic(1));
      const auto width = prices_.lowerDataWidth(node);
      if (provesNonemptyDataRegister(width)) {
        estimate.gates = plus(estimate.gates, math::Dyadic(2));
        Price preparation{};
        prices_.addPreparationFloor(preparation, width, requests[source.parent].setting.controls.extra);
        estimate.cost = plus(estimate.cost, countFloor(preparation.cost));
        estimate.peak = greatest(estimate.peak, countFloor(preparation.peak));
      }
    } else {
      estimate.multiplier = times(estimate.multiplier, alpha);
    }
    estimate.cost = plus(estimate.cost, countFloor(other.cost));
    estimate.gates = plus(estimate.gates, countFloor(other.gates));
    estimate.ancillas = plus(estimate.ancillas, countFloor(other.ancillas));
    estimate.peak = greatest(estimate.peak, countFloor(other.peak));
  } else if (node.op == Op::scale || node.op == Op::sum) {
    const auto factor = prices_.factorAt(node);
    estimate.multiplier = times(estimate.multiplier, factor ? alphaFloor(*factor) : std::nullopt);
  }
  auto &all = estimates_[child];
  if (!all) {
    all = estimate;
    return;
  }
  all->multiplier = least(all->multiplier, estimate.multiplier);
  all->alpha = least(all->alpha, estimate.alpha);
  all->cost = least(all->cost, estimate.cost);
  all->gates = least(all->gates, estimate.gates);
  all->ancillas = least(all->ancillas, estimate.ancillas);
  all->peak = least(all->peak, estimate.peak);
}

bool TargetCompletionBounds::couldBeBeaten(const OptionRequest &root, const Estimate &estimate, const Price &floor) {
  const Bound alpha = plus(times(estimate.multiplier, alphaFloor(floor.alpha)), estimate.alpha);
  const Bound cost = times(alpha, plus(estimate.cost, countFloor(floor.cost)));
  const Bound qubits = plus(plus(plus(countFloor(root.floor->width), estimate.ancillas), countFloor(floor.ancillas)),
                            greatest(estimate.peak, countFloor(floor.peak)));
  const Bound gates = plus(estimate.gates, countFloor(floor.gates));
  if (!alpha || !cost || !qubits || !gates) {
    return false; // a coordinate with no bound: no exact check is scheduled
  }
  // Use the estimates to schedule exact checks. A request is cut only by a
  // certified lower bound on every way it can reach the target.
  return root.index->couldHaveDominator(
      {.alpha = *alpha, .alphaCost = *cost, .qubits = *qubits, .gates = *gates, .efficient = floor.efficient});
}

void TargetCompletionBounds::combineUse(llvm::ArrayRef<OptionRequest> requests, RequestId child,
                                        const UseSource &source) {
  const auto &parent = completed_[source.parent];
  if (!parent || !spendStep()) {
    return;
  }
  auto completion = *parent;
  auto &exact = prices_.exact();
  const auto &stage = plan_.stages[requests[source.parent].stage];
  if (!source.bypass && source.sibling) {
    auto sibling = *requests[*source.sibling].floor;
    if (stage.op == Op::add) {
      sibling.alpha = exact.mul_open(completion.multiplier, sibling.alpha);
    } else {
      completion.multiplier = exact.mul_open(completion.multiplier, sibling.alpha);
      sibling.alpha = exact.number(math::Rational(1));
    }
    // Accumulate lower count bounds through the same operations as other
    // use floors. The alpha offset has already been put in target units.
    const auto width = stage.op == Op::add ? prices_.lowerDataWidth(stage) : math::OpenInteger{};
    completion.other = prices_.joinFloor(completion.other, sibling, stage.op, width);
    if (stage.op == Op::add) {
      prices_.addPreparationFloor(completion.other, width, requests[source.parent].setting.controls.extra);
    }
  } else if (stage.op == Op::scale || stage.op == Op::sum) {
    const auto factor = prices_.factorAt(stage);
    completion.multiplier = factor ? exact.mul_open(completion.multiplier, *factor) : exact.number(math::Rational(0));
    completion.other.alphaIsOpen |= factor && exact.reads_found(*factor);
  }
  auto &all = completed_[child];
  if (!all) {
    all = std::move(completion);
    return;
  }
  // Every alpha and every scale is nonnegative. Taking the coordinatewise
  // minima gives a lower bound even when different uses supply the minima.
  const auto order = prices_.compare(all->multiplier, completion.multiplier);
  if (order > 0) {
    all->multiplier = completion.multiplier;
  } else if (order == std::partial_ordering::unordered) {
    all->multiplier = exact.number(math::Rational(0));
  }
  all->other = prices_.lowerEnvelope(all->other, completion.other);
}

void TargetCompletionBounds::completeUses(llvm::ArrayRef<OptionRequest> requests, RequestId request) {
  llvm::SmallVector<std::pair<RequestId, bool>> pending{{request, false}};
  while (!pending.empty()) {
    const auto [current, ready] = pending.pop_back_val();
    if (completed_[current]) {
      continue;
    }
    const auto &sources = requests[current].useSources;
    if (ready) {
      if (llvm::all_of(sources, [&](const UseSource &source) { return completed_[source.parent].has_value(); })) {
        for (const auto &source : sources) {
          combineUse(requests, current, source);
        }
      }
    } else {
      pending.emplace_back(current, true);
      for (const auto &source : sources) {
        if (!completed_[source.parent]) {
          pending.emplace_back(source.parent, false);
        }
      }
    }
  }
}

bool TargetCompletionBounds::beaten(llvm::ArrayRef<OptionRequest> requests, RequestId request, const Price &floor) {
  if (request == 0 || !haveWitnesses_ || request >= estimates_.size() || !estimates_[request] ||
      requests[request].reachesRootUnchanged || !spendStep() ||
      !couldBeBeaten(requests.front(), *estimates_[request], floor)) {
    return false;
  }
  completeUses(requests, request);
  if (!completed_[request]) {
    return false;
  }
  const auto &completion = *completed_[request];
  const auto &root = requests.front();
  auto &exact = prices_.exact();
  math::OpenIntegers counts(exact);
  auto target = completion.other;
  target.alpha = exact.add(target.alpha, exact.mul_open(completion.multiplier, floor.alpha));
  target.alphaCost = {};
  target.alphaIsOpen |= floor.alphaIsOpen;
  target.alphaBounds = target.alphaIsOpen ? std::nullopt : prices_.boundsOf(target.alpha);
  target.cost = counts.sum(target.cost, floor.cost);
  target.gates = counts.sum(target.gates, floor.gates);
  target.ancillas = counts.sum(target.ancillas, floor.ancillas);
  target.peak = counts.larger(target.peak, floor.peak);
  // The root's own width floor also applies where an intermediate operation
  // changes the operand's data registers.
  target.qubits = counts.sum(counts.sum(root.floor->width, target.ancillas), target.peak);
  target.efficient = floor.efficient;
  return !counts.failure() && mayHaveBoundWitness(target, true, fewestGates_, {}) &&
         root.index->findDominator(target, [&](std::size_t label) {
           return prices_.strictlyBeatsBound(root.options[label].price, target, fewestGates_);
         });
}

} // namespace marble::select::exact_selection
