#include "ExactSelectionSeeds.h"

#include "ExactSelectionBounds.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {

void SelectionSeeds::prefer(Candidates &candidates, SeedId seed) {
  const auto &price = seeds_[seed].estimate;
  for (const auto [index, measure] : llvm::enumerate(firstMeasures)) {
    auto &best = candidates.first[index];
    const auto earlier = [&] {
      auto order = prices_.comparePrices(price, seeds_[*best].estimate, measure);
      for (const auto other : firstMeasures) {
        if (order != 0) {
          break;
        }
        if (other != measure) {
          order = prices_.comparePrices(price, seeds_[*best].estimate, other);
        }
      }
      return order < 0;
    };
    if (!best || earlier()) {
      best = seed;
    }
  }
}

std::expected<void, math::Error> SelectionSeeds::prepareClass(StageId id) {
  const auto &node = plan_.stages[id];
  auto &candidates = stages_[id];
  for (const auto offers : {llvm::ArrayRef(node.offers), llvm::ArrayRef(node.written)}) {
    for (const auto &offer : offers) {
      std::optional<Price> floor;
      MARBLE_ASSIGN_OR_RETURN(floor, prices_.floorAcrossControls(*offer));
      if (!floor) {
        continue;
      }
      if (!readings_.controls[id].extra && !readings_.controls[id].branches) {
        std::optional<Label> priced;
        MARBLE_ASSIGN_OR_RETURN(priced, prices_.price(offer, {}));
        if (priced) {
          *floor = std::move(priced->price);
        }
      }
      MARBLE_RETURN_IF_ERROR(readOfferFloors(id, offer, *floor));
      candidates.hasZero |= floor->zero;
      const auto seed = seeds_.size();
      seeds_.push_back({.stage = id, .estimate = std::move(*floor), .realization = offer});
      candidates.offered.push_back(seed);
      prefer(candidates, seed);
    }
  }
  if (node.component) {
    // When every expansion spends more than this component permits, the
    // offers already give the complete set of floors.
    const auto limit = plan_.componentStepLimits[*node.component];
    if (llvm::any_of(node.operands,
                     [&](StageId alternative) { return cycleFacts_->leastSteps[alternative] <= limit; })) {
      candidates.floors.fill({.base = cycleFacts_->floors[id]});
    }
    return {};
  }
  for (const auto operand : node.operands) {
    const auto &child = stages_[operand];
    for (const auto [here, there] : llvm::zip_equal(candidates.floors, child.floors)) {
      includeFloor(here, there);
    }
    candidates.hasZero |= child.hasZero;
    for (const auto seed : child.first) {
      if (seed) {
        prefer(candidates, *seed);
      }
    }
  }
  return {};
}

void SelectionSeeds::prepareJoin(StageId id) {
  readJoinFloors(id);
  const auto &node = plan_.stages[id];
  auto &candidates = stages_[id];
  const auto &left = stages_[node.operands.front()];
  const auto &right = stages_[node.operands.back()];
  const bool unary = node.operands.size() == 1;
  const bool sum = node.op == Op::add;
  const auto width = prices_.lowerDataWidth(node);
  const auto joined = [&](const Price &a, const Price &b) {
    return unary ? scaleFloor(prices_, node, a) : prices_.joinFloor(a, b, node.op, width);
  };

  llvm::SmallVector<llvm::SmallVector<SeedId, 2>, firstMeasures.size()> composed;
  for (const auto [i, a] : llvm::enumerate(left.first)) {
    const auto b = right.first[i];
    if (!a || !b) {
      continue;
    }
    const auto &first = seeds_[*a];
    const auto &second = seeds_[*b];
    if (sum && (first.estimate.zero || second.estimate.zero)) {
      prefer(candidates, first.estimate.zero ? *b : *a);
      continue;
    }
    llvm::SmallVector<SeedId, 2> operands{*a};
    llvm::SmallVector<RealizationRef, 2> realizations{first.realization};
    if (!unary) {
      operands.push_back(*b);
      realizations.push_back(second.realization);
    }
    if (llvm::is_contained(composed, operands)) {
      continue;
    }
    composed.push_back(operands);
    auto estimate = joined(first.estimate, second.estimate);
    estimate.zero = !estimate.alphaIsOpen && prices_.exact().is_zero(estimate.alpha) == math::Truth::yes;
    const auto seed = seeds_.size();
    seeds_.push_back({.stage = id,
                      .estimate = std::move(estimate),
                      .realization = withOrdinaryOperands(*readings_.joins[id], realizations),
                      .operands = std::move(operands)});
    prefer(candidates, seed);
  }
}

std::expected<void, math::Error> SelectionSeeds::prepare() {
  stages_.resize(plan_.stages.size());
  for (const auto [id, node] : llvm::enumerate(plan_.stages)) {
    MARBLE_RETURN_IF_ERROR(
        prices_.exact().context().spend_ops(math::SaturatingCount(1), "preparing exact selection states"));
    if (node.op == Op::leaf) {
      MARBLE_RETURN_IF_ERROR(prepareClass(id));
    } else if (!node.component) {
      prepareJoin(id);
    }
  }
  return {};
}

SelectionSeeds::QuoteKey SelectionSeeds::quoteKey(SeedId seed, Controls controls) const {
  const auto observed = readings_.observed(seeds_[seed].stage, controls);
  return {seed, observed.extra, observed.branches};
}

std::expected<const Label *, math::Error> SelectionSeeds::quoteSeed(SeedId seed, Controls controls) {
  const auto root = quoteKey(seed, controls);
  struct Frame {
    QuoteKey key;
    std::size_t next = 0;
  };
  llvm::SmallVector<Frame> pending{{.key = root}};
  while (!pending.empty()) {
    auto &[key, next] = pending.back();
    if (quotes_.contains(key)) {
      pending.pop_back();
      continue;
    }
    const auto [id, extra, branches] = key;
    const auto &reading = seeds_[id];
    if (reading.operands.empty()) {
      std::optional<Label> priced;
      MARBLE_ASSIGN_OR_RETURN(priced,
                              prices_.price(reading.realization, (Controls{.extra = extra, .branches = branches})));
      if (!priced) {
        return std::unexpected(math::internal_error("An exact selection witness lost its price").error());
      }
      quotes_.try_emplace(key, std::move(*priced));
      pending.pop_back();
      continue;
    }
    const auto &node = plan_.stages[reading.stage];
    const auto operandKey = [&](std::size_t side) {
      return quoteKey(reading.operands[side], controlsOf(node, side, {.extra = extra, .branches = branches}));
    };
    if (next < reading.operands.size()) {
      const auto child = operandKey(next++);
      if (!quotes_.contains(child)) {
        pending.push_back({.key = child});
      }
      continue;
    }
    llvm::SmallVector<const Price *, 2> operands;
    for (const auto side : llvm::seq(reading.operands.size())) {
      operands.push_back(&quotes_.find(operandKey(side))->second.price);
    }
    MARBLE_RETURN_IF_ERROR(
        prices_.exact().context().spend_ops(math::SaturatingCount(1), "pricing exact selection joins"));
    Price price;
    MARBLE_ASSIGN_OR_RETURN(
        price, prices_.pricePair(*readings_.joins[reading.stage], operands, {.extra = extra, .branches = branches}));
    quotes_.try_emplace(key, Label{.realization = reading.realization, .price = std::move(price)});
    pending.pop_back();
  }
  return &quotes_.find(root)->second;
}

std::expected<Labels, math::Error> SelectionSeeds::quote(StageId stage, Controls controls) {
  const auto &candidates = stages_[stage];
  auto selected = candidates.offered;
  for (const auto seed : candidates.first) {
    if (seed && !llvm::is_contained(selected, *seed)) {
      selected.push_back(*seed);
    }
  }
  Labels result;
  for (const auto seed : selected) {
    MARBLE_TRY(priced, quoteSeed(seed, controls));
    result.push_back(*priced);
  }
  return result;
}

} // namespace marble::select::exact_selection
