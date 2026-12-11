#include "ExactSelectionSeeds.h"

#include "ExactSelectionBounds.h"
#include "marble/Support/Check.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {

std::size_t SelectionSeeds::floorSetting(Controls controls) {
  const auto extra = std::min<unsigned>(controls.extra, ladderControls);
  const auto effective = std::min(extra, controls.extra - std::min(controls.extra, controls.branches));
  return (extra * (extra + 1) / 2) + effective;
}

std::optional<Price> SelectionSeeds::floor(StageId stage, Controls controls) const {
  const auto &cell = stages_[stage].floors[floorSetting(controls)];
  auto result = cell.base;
  if (result && controls.extra > ladderControls) {
    const auto more = controls.extra - ladderControls;
    const auto effective = controls.extra - std::min(controls.extra, controls.branches);
    const auto moreEffective = effective > ladderControls ? effective - ladderControls : 0;
    addGrowth(*result, cell.extra, more);
    addGrowth(*result, cell.effective, moreEffective);
    // Workspace is a maximum of live requirements. Either the extra
    // controls or the diagonal increase can establish its lower bound.
    const auto peak = std::max(cell.extra.peak * math::Integer::from_natural(more),
                               cell.effective.peak * math::Integer::from_natural(moreEffective));
    if (const auto *base = result->peak.written()) {
      result->peak = *base + peak;
    }
    if (const auto *base = result->qubits.written()) {
      result->qubits = *base + peak;
    }
  }
  return result;
}

void SelectionSeeds::addGrowth(Price &price, const Growth &growth, unsigned amount) {
  const auto times = math::Integer::from_natural(amount);
  if (const auto *cost = price.cost.written()) {
    price.cost = *cost + growth.cost * times;
    price.alphaCost = {};
  }
  if (const auto *gates = price.gates.written()) {
    price.gates = *gates + growth.gates * times;
  }
}

SelectionSeeds::Growth SelectionSeeds::growthBetween(const Price &lower, const Price &higher) {
  const auto difference = [](const math::OpenInteger &a, const math::OpenInteger &b) {
    return a.written() && b.written() ? std::max(math::Integer(0), *b.written() - *a.written()) : math::Integer(0);
  };
  return {.cost = difference(lower.cost, higher.cost),
          .gates = difference(lower.gates, higher.gates),
          .peak = difference(lower.peak, higher.peak)};
}

Controls SelectionSeeds::anotherControl(Controls controls, bool tolerated) {
  ++controls.extra;
  controls.branches += static_cast<unsigned>(tolerated);
  return controls;
}

void SelectionSeeds::includeFloor(Floor &current, Floor candidate) {
  if (!candidate.base) {
    return;
  }
  if (!current.base) {
    current = std::move(candidate);
    return;
  }
  current.base = prices_.lowerEnvelope(*current.base, *candidate.base);
  current.extra.cost = std::min(current.extra.cost, candidate.extra.cost);
  current.extra.gates = std::min(current.extra.gates, candidate.extra.gates);
  current.extra.peak = std::min(current.extra.peak, candidate.extra.peak);
  current.effective.cost = std::min(current.effective.cost, candidate.effective.cost);
  current.effective.gates = std::min(current.effective.gates, candidate.effective.gates);
  current.effective.peak = std::min(current.effective.peak, candidate.effective.peak);
}

std::expected<void, math::Error> SelectionSeeds::readOfferFloors(StageId id, const RealizationRef &offer,
                                                                 const Price &fallback) {
  // Between changes of control form or rotation decomposition, every
  // count and workspace maximum is nondecreasing in both control readings.
  // Inventory phases have their own groups and can use independent forms.
  const auto settled = [](const auto &groups) {
    return llvm::none_of(groups, [](const GateGroup &group) {
      return group.whereControlled && group.whereControlled->from > ladderControls;
    });
  };
  const auto *inventory = offer->leaf ? &offer->leaf->inventory : nullptr;
  const bool haveRegimes = inventory != nullptr && settled(inventory->groups) &&
                           llvm::all_of(inventory->phases, [&](const auto &phase) { return settled(phase.groups); });
  for (unsigned extra = 0; extra <= ladderControls; ++extra) {
    for (unsigned effective = 0; effective <= extra; ++effective) {
      const Controls controls{.extra = extra, .branches = extra - effective};
      auto &current = stages_[id].floors[floorSetting(controls)];
      if (haveRegimes && (readings_.controls[id].extra || readings_.controls[id].branches)) {
        MARBLE_TRY(priced, prices_.price(offer, controls));
        if (priced) {
          Floor reading{.base = priced->price};
          if (extra == ladderControls) {
            MARBLE_TRY(branch, prices_.price(offer, anotherControl(controls, true)));
            if (branch) {
              reading.extra = growthBetween(priced->price, branch->price);
              if (effective == ladderControls) {
                MARBLE_TRY(nonBranch, prices_.price(offer, anotherControl(controls, false)));
                if (nonBranch) {
                  reading.effective = growthBetween(branch->price, nonBranch->price);
                  reading.effective.peak = growthBetween(priced->price, nonBranch->price).peak;
                }
              }
            }
          }
          includeFloor(current, std::move(reading));
          continue;
        }
      }
      includeFloor(current, {.base = fallback});
    }
  }
  return {};
}

void SelectionSeeds::readJoinFloors(StageId id) {
  const auto &node = plan_.stages[id];
  auto &candidates = stages_[id];
  const auto leftId = node.operands.front();
  const auto rightId = node.operands.back();
  const auto &left = stages_[leftId];
  const auto &right = stages_[rightId];
  const bool unary = node.operands.size() == 1;
  const bool sum = node.op == Op::add;
  const auto width = prices_.lowerDataWidth(node);
  const auto base = [&](Controls controls) -> std::optional<Price> {
    const auto first = floor(leftId, controlsOf(node, 0, controls));
    const auto second = unary ? first : floor(rightId, controlsOf(node, 1, controls));
    if (!first || !second) {
      return std::nullopt;
    }
    auto result = unary ? scaleFloor(prices_, node, *first) : prices_.joinFloor(*first, *second, node.op, width);
    if (sum) {
      prices_.addPreparationFloor(result, width, controls.extra);
    }
    return result;
  };
  const auto sample = [&](Controls controls, auto &&readFloor) {
    Floor result{.base = readFloor(controls)};
    if (result.base && controls.extra == ladderControls) {
      const auto more = readFloor(anotherControl(controls, true));
      if (more) {
        result.extra = growthBetween(*result.base, *more);
        if (controls.branches == 0) {
          const auto nonBranch = readFloor(anotherControl(controls, false));
          if (nonBranch) {
            result.effective = growthBetween(*more, *nonBranch);
            result.effective.peak = growthBetween(*result.base, *nonBranch).peak;
          }
        }
      }
    }
    return result;
  };
  for (unsigned extra = 0; extra <= ladderControls; ++extra) {
    for (unsigned effective = 0; effective <= extra; ++effective) {
      const Controls controls{.extra = extra, .branches = extra - effective};
      auto &current = candidates.floors[floorSetting(controls)];
      includeFloor(current, sample(controls, base));
      if (sum && left.hasZero) {
        includeFloor(current, sample(controls, [&](Controls incoming) { return floor(rightId, incoming); }));
      }
      if (sum && right.hasZero) {
        includeFloor(current, sample(controls, [&](Controls incoming) { return floor(leftId, incoming); }));
      }
    }
  }
  candidates.hasZero = sum ? left.hasZero && right.hasZero : left.hasZero || right.hasZero;
  if (unary && (node.op == Op::scale || node.op == Op::sum)) {
    const auto factor = prices_.factorAt(node);
    candidates.hasZero |= factor && prices_.exact().is_zero(*factor) == math::Truth::yes;
  }
}

} // namespace marble::select::exact_selection
