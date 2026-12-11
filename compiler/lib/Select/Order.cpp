#include "Order.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <compare>
#include <limits>
#include <optional>
#include <string>

#include "Compile/Frontier.h"
#include "marble/math/Sorting.h"

namespace marble::select {

namespace {

template <class T> int three(const T &a, const T &b) {
  const std::weak_ordering order = std::weak_order(a, b);
  return order < 0 ? -1 : order > 0 ? 1 : 0;
}

} // namespace

int textBefore(std::string_view a, std::string_view b) {
  return a.size() != b.size() ? three(a.size(), b.size()) : three(a, b);
}

namespace {

struct PricedCandidate {
  RealizationRef realization;
  // The realization owns its cached prices for the lifetime of the comparison.
  const Values *prices;
  mutable std::optional<std::string> description;

  const std::string &text(math::ExactExprs &exact) const {
    if (!description) {
      description = compile::describeForOrder(*realization, exact);
    }
    return *description;
  }
};

mlir::FailureOr<PricedCandidate> priceForOrder(Selector &selector, const RealizationRef &realization) {
  MARBLE_CHECK(prices, selector.values(realization));
  return PricedCandidate{.realization = realization, .prices = *prices, .description = std::nullopt};
}

// Compare costs at each target in value order, then the efficient mark.
int compareCosts(llvm::ArrayRef<std::size_t> targetOrder, const PricedCandidate &a, const PricedCandidate &b) {
  const Values &p = *a.prices;
  const Values &q = *b.prices;
  for (const std::size_t k : targetOrder) {
    if (const int order = three(p.past[k].has_value(), q.past[k].has_value()); order != 0) {
      return order;
    }
    if (p.past[k]) {
      continue;
    }
    const Enclosure none(math::Dyadic::infinity(), math::Dyadic::infinity()); // after every enclosure
    const Enclosure pa = p.alphaBounds[k].value_or(none);
    const Enclosure qa = q.alphaBounds[k].value_or(none);
    for (const int order : {three(static_cast<int>(p.open[k]), static_cast<int>(q.open[k])), three(pa.first, qa.first),
                            three(pa.second, qa.second), three(p.t[k], q.t[k]), three(p.r[k], q.r[k]),
                            three(p.qubits[k], q.qubits[k]), three(p.gates[k], q.gates[k])}) {
      if (order != 0) {
        return order;
      }
    }
  }
  return three(b.realization->efficient, a.realization->efficient);
}

int comparePriced(llvm::ArrayRef<std::size_t> targetOrder, math::ExactExprs &exact, const PricedCandidate &a,
                  const PricedCandidate &b) {
  const int costs = compareCosts(targetOrder, a, b);
  return costs != 0 ? costs : textBefore(a.text(exact), b.text(exact));
}

} // namespace

mlir::FailureOr<int> compareCanonical(Selector &selector, math::ExactExprs &exact, const RealizationRef &a,
                                      const RealizationRef &b) {
  MARBLE_CHECK(left, priceForOrder(selector, a));
  MARBLE_CHECK(right, priceForOrder(selector, b));
  return comparePriced(selector.targetOrder(), exact, *left, *right);
}

mlir::LogicalResult canonicalOrder(Selector &selector, std::vector<RealizationRef> &set, math::ExactExprs &exact) {
  std::vector<PricedCandidate> candidates;
  candidates.reserve(set.size());
  for (const RealizationRef &realization : set) {
    MARBLE_CHECK(candidate, priceForOrder(selector, realization));
    candidates.push_back(*std::move(candidate));
  }
  const auto before = [&](const PricedCandidate &a, const PricedCandidate &b) {
    return comparePriced(selector.targetOrder(), exact, a, b) < 0;
  };
  // A set already in order (a class frontier thinned right after it was sorted) costs one pass.
  if (!std::ranges::is_sorted(candidates, before)) {
    marble::sort(candidates, before);
  }
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    set[i] = std::move(candidates[i].realization);
  }
  return mlir::success();
}

} // namespace marble::select
