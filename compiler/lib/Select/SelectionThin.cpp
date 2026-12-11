// The class budget (Budget::candidates_per_class; Selection.h's thin). A set of candidates past the budget is thinned,
// within each value of the efficient mark, to its least α (the cost model's cost breaking ties) and its least α·cost
// (best's rules, the two headlines'; T + R by default), its least T, R and qubits at the first target (and Cliffords,
// where the model counts them), and one candidate per cell of a geometric grid over the rest (α's enclosure's lower
// end, T, R, qubits and those Cliffords there; a cell is a value's binary exponent and its top significand bits, from
// about 1/B of relative width, the bits halved until the set fits: gridCell, integer arithmetic). The report names the
// thinned class and the frontier limit. The baseline is costed outside the dynamic programming, so however much is
// thinned the result never regresses against it.

#include "marble/Support/Check.h"
#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <tuple>

#include "Order.h"
#include "Selection.h"
#include "Skyline.h"
#include "marble/math/Sorting.h"

namespace marble::select {

math::Integer thinningCost(const math::Integer &t, const math::Integer &r, const math::Integer &cliffords,
                           const math::Integer &weightR, const math::Integer &weightC) {
  return t + (weightR * r) + (weightC * cliffords);
}

mlir::LogicalResult Selector::thin(std::vector<RealizationRef> &set, saturate::ClassId c) {
  const std::uint64_t budget = seeded_.queries->context().budget().candidates_per_class;
  if (set.size() <= budget) {
    return mlir::success();
  }
  // The set's order decides ties below.
  MARBLE_CHECK_OK(canonicalOrder(*this, set, combine_.exact));
  std::vector<const Values *> vs;
  vs.reserve(set.size());
  for (const RealizationRef &p : set) {
    MARBLE_CHECK(v, values(p));
    vs.push_back(*v);
  }
  // the coordinates at the first target: α's enclosure's lower end, T, R, qubits, the Cliffords where the model counts
  // them (0 otherwise: no cell more), all exact, and the cost that breaks a cell's ties (a representative of a cell,
  // not an order: T + R by default) (none past a budget or found there)
  const CostModel &model = combine_.model;
  const math::Integer weightR = model.cost(math::Integer(0), math::Integer(1), math::Integer(0));
  const math::Integer weightC = model.cost(math::Integer(0), math::Integer(0), math::Integer(1));
  struct Coordinates {
    math::Dyadic alpha, t, r, qubits, cliffords;
    math::Integer cost;
  };
  const std::size_t f = targetOrder().front(); // the first target by value, whatever order they were asked in
  const auto coordinates = [&](std::size_t i) -> std::optional<Coordinates> {
    const Values &v = *vs[i];
    if (v.past.size() <= f || v.past[f] || v.open[f] != Values::Open::none || !v.alphaBounds[f]) {
      return std::nullopt;
    }
    const math::Integer cliffords = model.countsCliffords() ? v.cliffords[f] : math::Integer(0);
    return Coordinates{.alpha = v.alphaBounds[f]->first,
                       .t = math::Dyadic::of(v.t[f]),
                       .r = math::Dyadic::of(v.r[f]),
                       .qubits = math::Dyadic::of(v.qubits[f]),
                       .cliffords = math::Dyadic::of(cliffords),
                       .cost = thinningCost(v.t[f], v.r[f], cliffords, weightR, weightC)};
  };
  std::vector<bool> kept(set.size(), false);
  std::vector<std::size_t> rest;
  for (const bool efficient : {true, false}) {
    std::vector<RealizationRef> group;
    std::vector<std::size_t> index;
    for (std::size_t i = 0; i < set.size(); ++i) {
      if (set[i]->efficient == efficient) {
        group.push_back(set[i]);
        index.push_back(i);
      }
    }
    if (group.empty()) {
      continue;
    }
    for (const bool cost : {false, true}) { // the headlines' rules
      MARBLE_CHECK(b, best(group, cost));
      for (std::size_t g = 0; g < group.size(); ++g) {
        kept[index[g]] = kept[index[g]] || group[g] == *b;
      }
    }
    // the least T, R and qubits at the first target, and Cliffords where the model counts them: the first such in the
    // set's order
    std::vector<std::vector<math::Integer> Values::*> fields{&Values::t, &Values::r, &Values::qubits};
    if (model.countsCliffords()) {
      fields.push_back(&Values::cliffords);
    }
    for (const auto &field : fields) {
      std::optional<std::size_t> least;
      for (const std::size_t i : index) {
        if (vs[i]->past.size() > f && !vs[i]->past[f] && (!least || ((*vs[i]).*field)[f] < ((*vs[*least]).*field)[f])) {
          least = i;
        }
      }
      if (least) {
        kept[*least] = true;
      }
    }
    for (const std::size_t i : index) {
      if (!kept[i]) {
        rest.push_back(i);
      }
    }
  }
  // the grid over the rest: one per cell, the least α there (the cost breaking ties, then the set's order)
  const std::size_t picks = static_cast<std::size_t>(std::ranges::count(kept, true));
  std::vector<std::size_t> chosen;
  // the grid's resolution, in mantissa bits: 2^−bits the ratio's excess over 1, from the budget's, halved (a bit fewer)
  // until the cells fit, then the exponent's alone, shifted right (gridCell)
  const int finest = std::min(static_cast<int>(std::bit_width(budget)), kMantissaBits - 1);
  for (int bits = finest;; --bits) {
    using Cell = std::tuple<bool, GridCell, GridCell, GridCell, GridCell, GridCell>;
    std::map<Cell, std::size_t> cells;
    for (const std::size_t i : rest) {
      const std::optional<Coordinates> at = coordinates(i);
      const Cell key =
          at ? Cell(set[i]->efficient, gridCell(at->alpha, bits), gridCell(at->t, bits), gridCell(at->r, bits),
                    gridCell(at->qubits, bits), gridCell(at->cliffords, bits))
             : Cell(set[i]->efficient, GridCell(std::numeric_limits<std::int64_t>::max(), 0), {}, {}, {}, {});
      const auto [it, made] = cells.try_emplace(key, i);
      if (!made && at) {
        const std::optional<Coordinates> there = coordinates(it->second);
        if (there && std::tuple(at->alpha, at->cost) < std::tuple(there->alpha, there->cost)) {
          it->second = i;
        }
      }
    }
    chosen.clear();
    for (const auto &[key, i] : cells) {
      chosen.push_back(i);
    }
    // a grid whose cells no longer merge (every coordinate in one cell a value) ends the doubling
    if (picks + chosen.size() <= budget || bits < -kExponentBits) { // the exponent's range: every cell the same
      break;
    }
  }
  marble::sort(chosen);
  if (picks + chosen.size() > budget) { // past the grid's merging: the first in the set's order
    chosen.resize(budget > picks ? budget - picks : 0);
  }
  for (const std::size_t i : chosen) {
    kept[i] = true;
  }
  std::vector<RealizationRef> out;
  for (std::size_t i = 0; i < set.size(); ++i) {
    if (kept[i]) {
      out.push_back(std::move(set[i]));
    }
  }
  outcome_.include(
      NotFinished{.attempt = "candidate enumeration",
                  .reason = UnfinishedReason::frontierLimit,
                  .remedy = math::BudgetRemedy::forSetting(math::knobName(math::Knob::candidates_per_class), budget,
                                                           std::to_string(set.size()))});
  set = std::move(out);
  const std::uint32_t root = seeded_.graph->find(c).value;
  if (!std::ranges::contains(thinned_, root)) {
    thinned_.push_back(root);
  }
  return mlir::success();
}

} // namespace marble::select
