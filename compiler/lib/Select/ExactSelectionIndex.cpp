#include "ExactSelectionIndex.h"

#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

#include <bit>
#include <numeric>
#include <tuple>

namespace marble::select::exact_selection {

PriceIndex::Box PriceIndex::boxOf(const Price &price, std::size_t componentSteps) {
  math::ExactExprs &x = prices_.exact();
  const auto count = [&](Dimension coordinate, const math::OpenInteger &value, Box &box) {
    const auto dimension = static_cast<std::size_t>(coordinate);
    std::tie(box.lower[dimension], box.upper[dimension]) = countEnclosure(x, value); // exact ends
  };
  Box box{};
  const auto setAlpha = [&](Dimension coordinate, const std::optional<Enclosure> &bounds) {
    const auto dimension = static_cast<std::size_t>(coordinate);
    box.lower[dimension] = bounds ? bounds->first : math::Dyadic::negative_infinity();
    box.upper[dimension] = bounds ? bounds->second : math::Dyadic::infinity();
  };
  setAlpha(Dimension::alpha, price.alphaBounds);
  if (price.alphaBounds && price.alpha != math::XId{}) { // a closed alpha (an open one has no enclosure)
    box.leastAlpha = {.value = price.alpha, .inward = price.alphaBounds->second};
    box.greatestAlpha = {.value = price.alpha, .inward = price.alphaBounds->first};
  }
  if (matchingAlpha_) {
    const auto alpha = static_cast<std::size_t>(Dimension::alpha);
    const auto opposite = static_cast<std::size_t>(Dimension::oppositeAlpha);
    box.lower[opposite] = -box.upper[alpha];
    box.upper[opposite] = -box.lower[alpha];
  }
  if (atRoot_) {
    setAlpha(Dimension::cost, price.alphaIsOpen ? std::nullopt : prices_.boundsOf(prices_.scaledCost(price)));
    count(Dimension::qubits, price.qubits, box);
  } else {
    count(Dimension::cost, price.cost, box);
    count(Dimension::width, price.width, box);
    count(Dimension::ancillas, price.ancillas, box);
    count(Dimension::peak, price.peak, box);
  }
  if (fewestGates_) {
    // Written gates only break ties in the frontier run. A proved advantage can cover despite more gates.
    count(Dimension::gates, price.gates, box);
  }
  const auto efficiency = static_cast<std::size_t>(Dimension::efficiency);
  box.lower[efficiency] = box.upper[efficiency] = math::Dyadic(price.efficient ? 0 : 1);
  const auto steps = static_cast<std::size_t>(Dimension::componentSteps);
  box.lower[steps] = box.upper[steps] = math::Dyadic(static_cast<std::int64_t>(componentSteps));
  return box;
}

bool PriceIndex::decidedLess(math::XId left, math::XId right) {
  const std::partial_ordering order = prices_.compare(left, right);
  undecidedOrder_ = undecidedOrder_ || order == std::partial_ordering::unordered;
  return order < 0; // false where undecided: a search that met an undecided comparison is not used
}

PriceIndex::GroupPlace PriceIndex::place(math::XId alpha) {
  undecidedOrder_ = false;
  const auto at =
      exactAlphas_.lower_bound([&](const Groups::value_type &group) { return decidedLess(group.first, alpha); });
  bool found = false;
  if (!undecidedOrder_ && at != exactAlphas_.end()) {
    const std::partial_ordering order = prices_.compare(at->first, alpha);
    undecidedOrder_ = order == std::partial_ordering::unordered;
    found = order == 0;
  }
  return {.at = at, .placed = !undecidedOrder_, .found = found && !undecidedOrder_};
}

std::partial_ordering PriceIndex::alphaOrder(const AlphaEnd &left, const AlphaEnd &right) const {
  if (left.value == math::XId{} || right.value == math::XId{}) {
    return std::partial_ordering::unordered;
  }
  const math::ExactExprs::Node &first = prices_.exact().node(left.value);
  const math::ExactExprs::Node &second = prices_.exact().node(right.value);
  if (first.op == math::XOp::number && second.op == math::XOp::number) {
    return first.number <=> second.number;
  }
  return prices_.compare(left.value, right.value);
}

PriceIndex::Box PriceIndex::unite(const Box &left, const Box &right) const {
  Box box{};
  for (const auto coordinate : llvm::seq(dimensions)) {
    box.lower[coordinate] = std::min(left.lower[coordinate], right.lower[coordinate]);
    box.upper[coordinate] = std::max(left.upper[coordinate], right.upper[coordinate]);
  }
  // Each end of the union is one side's: the one whose enclosure lies beyond the other side's projection, else the
  // one exact arithmetic finds beyond (`rightBeyond` greater where right's is); none where it decides neither, or
  // where a side has none (an end must hold for every member).
  const auto alpha = static_cast<std::size_t>(Dimension::alpha);
  const auto outer = [](const AlphaEnd &leftEnd, const AlphaEnd &rightEnd, bool rightEnclosedBeyond,
                        bool leftEnclosedBeyond, const auto &rightBeyond) -> AlphaEnd {
    if (leftEnd.value == math::XId{} || rightEnd.value == math::XId{}) {
      return {};
    }
    if (rightEnclosedBeyond || leftEnclosedBeyond) {
      return rightEnclosedBeyond ? rightEnd : leftEnd;
    }
    const std::partial_ordering order = rightBeyond();
    if (order > 0) {
      return rightEnd;
    }
    return order <= 0 ? leftEnd : AlphaEnd{};
  };
  box.leastAlpha = outer(left.leastAlpha, right.leastAlpha, right.leastAlpha.inward <= left.lower[alpha],
                         left.leastAlpha.inward <= right.lower[alpha],
                         [&] { return alphaOrder(left.leastAlpha, right.leastAlpha); });
  box.greatestAlpha = outer(left.greatestAlpha, right.greatestAlpha, right.greatestAlpha.inward >= left.upper[alpha],
                            left.greatestAlpha.inward >= right.upper[alpha],
                            [&] { return alphaOrder(right.greatestAlpha, left.greatestAlpha); });
  box.ungrouped = left.ungrouped || right.ungrouped;
  return box;
}

bool PriceIndex::walk(const Box &wanted, bool dominators, Visit visit, bool matchingAlpha, GroupedQuery grouped) {
  const auto possible = [&](const Box &box) {
    const auto &lower = dominators ? box : wanted;
    const auto &upper = dominators ? wanted : box;
    const auto alpha = static_cast<std::size_t>(Dimension::alpha);
    const auto opposite = static_cast<std::size_t>(Dimension::oppositeAlpha);
    const auto gate = static_cast<std::size_t>(Dimension::gates);
    const auto &left = lower.lower;
    const auto &right = upper.upper;
    const auto efficiency = static_cast<std::size_t>(Dimension::efficiency);
    const auto steps = static_cast<std::size_t>(Dimension::componentSteps);
    if (left[efficiency] > right[efficiency] || left[steps] > right[steps]) {
      return false;
    }
    const auto exactSeparation = [&](const Box &smaller, const Box &larger) {
      return smaller.leastAlpha.inward > larger.greatestAlpha.inward &&
             alphaOrder(smaller.leastAlpha, larger.greatestAlpha) > 0;
    };
    if (matchingAlpha &&
        (left[alpha] > right[alpha] || left[opposite] > right[opposite] || exactSeparation(upper, lower))) {
      return false;
    }
    if (fewestGates_ && left[gate] < right[gate]) {
      return true;
    }
    for (std::size_t axis = 0; axis < dimensions; ++axis) {
      if (axis != opposite && !(left[axis] <= right[axis])) {
        return false;
      }
    }
    return !exactSeparation(lower, upper);
  };
  // Each visit is charged before it is made; once the meter refuses, nothing more is visited.
  bool refused = false;
  const auto enter = [&] {
    if (refused ||
        !prices_.exact().context().spend_ops(math::SaturatingCount(1), "walking the exact selection index")) {
      refused = true;
      return false;
    }
    ++prices_.work().indexVisits;
    return true;
  };
  // A matching query whose alpha is placed among the groups reads its own value's group, and in the general trees
  // only the subtrees that hold an ungrouped member: no other member can match it.
  llvm::SmallVector<std::size_t> pending;
  const auto search = [&](const Blocks &blocks, bool onlyUngrouped) {
    if (blocks.onlyLabel) {
      if (!enter()) {
        return false;
      }
      const auto &box = live_.find(*blocks.onlyLabel)->second.box;
      return (!onlyUngrouped || box.ungrouped) && possible(box) && visit(*blocks.onlyLabel);
    }
    for (const auto &tree : blocks.trees) {
      if (tree.empty()) {
        continue;
      }
      pending.assign(1, 0);
      while (!pending.empty()) {
        if (!enter()) {
          return false;
        }
        const auto &node = tree[pending.pop_back_val()];
        if ((onlyUngrouped && !node.box.ungrouped) || !possible(node.box)) {
          continue;
        }
        if (!node.label) {
          pending.push_back(node.firstChild + 1);
          pending.push_back(node.firstChild);
        } else if (live_.contains(*node.label) && visit(*node.label)) {
          return true;
        }
      }
    }
    return false;
  };
  bool matched = grouped.own != nullptr && search(*grouped.own, false);
  matched = matched || search(blocks_, grouped.placed);
  if (!matched && !byAlpha_.empty()) {
    if (const auto point = matchingAlpha ? pointAlpha(wanted) : std::nullopt) {
      const auto bucket = byAlpha_.find(*point);
      matched = bucket != byAlpha_.end() && search(bucket->second, false);
    } else {
      const auto axis = static_cast<std::size_t>(Dimension::alpha);
      const auto end = matchingAlpha ? byAlpha_.upper_bound(wanted.upper[axis]) : byAlpha_.end();
      for (auto bucket = matchingAlpha ? byAlpha_.lower_bound(wanted.lower[axis]) : byAlpha_.begin();
           bucket != end && !matched && !refused; ++bucket) {
        matched = search(bucket->second, false);
      }
    }
  }
  return matched;
}

bool PriceIndex::findDominator(const Price &query, Visit visit, std::size_t componentSteps) {
  return walk(boxOf(query, componentSteps), true, visit, false, GroupedQuery{});
}

bool PriceIndex::couldHaveDominator(const TargetEstimate &estimate) {
  Box wanted{};
  wanted.upper[static_cast<std::size_t>(Dimension::alpha)] = estimate.alpha;
  wanted.upper[static_cast<std::size_t>(Dimension::cost)] = estimate.alphaCost;
  wanted.upper[static_cast<std::size_t>(Dimension::qubits)] = estimate.qubits;
  wanted.upper[static_cast<std::size_t>(Dimension::gates)] = estimate.gates;
  wanted.upper[static_cast<std::size_t>(Dimension::efficiency)] = math::Dyadic(estimate.efficient ? 0 : 1);
  return walk(wanted, true, [](std::size_t) { return true; }, false, GroupedQuery{});
}

namespace {

// high − low rounded up to 64 bits (an infinite end makes it +∞): a spread to choose a split by, never a bound (an
// exact difference of ends whose exponents lie far apart would take as many bits as their distance).
math::Dyadic difference(const math::Dyadic &high, const math::Dyadic &low) {
  return math::Dyadic::sum(high, -low, 64, math::Dyadic::Round::up);
}

// A part of a whole (whole > 0), compared with another exactly: a·d against c·b, no quotient rounded.
struct Share {
  math::Dyadic part;
  math::Dyadic whole;
  [[nodiscard]] bool above(const Share &o) const {
    using math::Dyadic;
    return Dyadic::product(part, o.whole, Dyadic::kExact, Dyadic::Round::down) >
           Dyadic::product(o.part, whole, Dyadic::kExact, Dyadic::Round::down);
  }
};

} // namespace

PriceIndex::Tree PriceIndex::build(llvm::ArrayRef<std::size_t> labels) const {
  if (labels.empty()) {
    return {};
  }
  if (labels.size() == 1) {
    return Tree{{.box = live_.find(labels.front())->second.box, .label = labels.front()}};
  }

  // Keep the endpoint lookups out of the comparisons. Both queries share a
  // partition of the same members and read their own conservative extrema.
  llvm::SmallVector<const Box *> boxes;
  boxes.reserve(labels.size());
  for (const auto label : labels) {
    boxes.push_back(&live_.find(label)->second.box);
  }
  const auto projection = [&](std::size_t point, std::size_t axis) { return boxes[point]->lower[axis]; };
  // Where enclosures' ends tie, an exact alpha comes before an open one, and exact alphas order exactly (alpha
  // ascending, its opposite descending), as ties where exact arithmetic does not decide. The order only shapes the
  // trees: each split takes members by their place in it, so that every member lands in exactly one half whatever the
  // comparisons gave, and the boxes, which the walks read, are the members' own.
  const auto alphaAxis = static_cast<std::size_t>(Dimension::alpha);
  const auto oppositeAxis = static_cast<std::size_t>(Dimension::oppositeAlpha);
  const auto exactAlphaOn = [&](const Box &box, std::size_t axis) -> std::optional<AlphaEnd> {
    const AlphaEnd end = axis == alphaAxis ? box.leastAlpha : axis == oppositeAxis ? box.greatestAlpha : AlphaEnd{};
    return end.value == math::XId{} ? std::nullopt : std::optional(end);
  };
  const auto order = [&](const Box &left, const Box &right, std::size_t axis) -> std::strong_ordering {
    if (left.lower[axis] != right.lower[axis]) {
      return left.lower[axis] < right.lower[axis] ? std::strong_ordering::less : std::strong_ordering::greater;
    }
    if (const auto first = exactAlphaOn(left, axis), second = exactAlphaOn(right, axis); first || second) {
      if (!first || !second) {
        return first ? std::strong_ordering::less : std::strong_ordering::greater;
      }
      const std::partial_ordering exact =
          axis == oppositeAxis ? alphaOrder(*second, *first) : alphaOrder(*first, *second);
      if (exact < 0 || exact > 0) {
        return exact < 0 ? std::strong_ordering::less : std::strong_ordering::greater;
      }
    }
    return std::strong_ordering::equal;
  };
  const auto earlier = [&](std::size_t left, std::size_t right, std::size_t axis) {
    const auto own = order(*boxes[left], *boxes[right], axis);
    return own != 0 ? own < 0 : labels[left] < labels[right];
  };

  // Partition only the orders that can be used by a descendant. Where a
  // projection ties, ranks of exact alphas give the split its spread.
  std::array<llvm::SmallVector<std::size_t>, dimensions> sorted;
  std::array<llvm::SmallVector<std::size_t, 0>, dimensions> places; // each member's place in sorted[axis]
  std::array<llvm::SmallVector<std::size_t, 0>, dimensions> ranks;
  llvm::SmallVector<std::size_t, dimensions> varying;
  Endpoint fullSpread{};
  std::array<std::size_t, dimensions> fullRank{};
  for (const auto axis : llvm::seq(dimensions)) {
    if (llvm::all_of(boxes, [&](const Box *box) { return order(*box, *boxes.front(), axis) == 0; })) {
      continue;
    }
    auto &points = sorted[axis];
    points.resize(labels.size());
    std::ranges::iota(points, std::size_t{0});
    marble::sort(points, [&](std::size_t left, std::size_t right) { return earlier(left, right, axis); });
    places[axis].resize(points.size());
    for (const auto [place, point] : llvm::enumerate(points)) {
      places[axis][point] = place;
    }
    const auto low = projection(points.front(), axis);
    const auto high = projection(points.back(), axis);
    fullSpread[axis] = low == high ? math::Dyadic() : difference(high, low);
    if (axis == alphaAxis || axis == oppositeAxis) {
      auto &rank = ranks[axis];
      rank.resize(points.size());
      std::size_t value = 0;
      for (const auto [first, next] :
           llvm::zip(llvm::ArrayRef(points).drop_back(), llvm::ArrayRef(points).drop_front())) {
        value += static_cast<std::size_t>(order(*boxes[first], *boxes[next], axis) != 0);
        rank[next] = value;
      }
      fullRank[axis] = value;
    }
    varying.push_back(axis);
  }
  if (varying.empty()) {
    // All lower endpoints coincide. Use a single order to keep the leaves
    // balanced and compute the upper extrema from the actual members.
    auto &points = sorted.front();
    points.resize(labels.size());
    std::ranges::iota(points, std::size_t{0});
    marble::sort(points, {}, [&](std::size_t point) { return labels[point]; });
    varying.push_back(0);
  }

  llvm::SmallVector<std::size_t> partitioned(labels.size());
  Tree tree;
  tree.reserve(2 * labels.size() - 1);
  tree.emplace_back();
  struct Range {
    std::size_t begin;
    std::size_t end;
    std::size_t node;
  };
  llvm::SmallVector<Range> pending{{.begin = 0, .end = labels.size(), .node = 0}};
  while (!pending.empty()) {
    const auto [begin, end, index] = pending.pop_back_val();
    auto &node = tree[index];
    if (end - begin == 1) {
      const auto point = sorted[varying.front()][begin];
      node.label = labels[point];
      node.box = *boxes[point];
      continue;
    }
    const auto spreadOf = [&](std::size_t axis) {
      const auto &points = sorted[axis];
      const auto &low = projection(points[begin], axis);
      const auto &high = projection(points[end - 1], axis);
      return low == high ? math::Dyadic() : difference(high, low);
    };
    auto axis = varying.front();
    Share largestSpread{.part = math::Dyadic(-1), .whole = math::Dyadic(1)};
    for (const auto coordinate : varying) {
      const math::Dyadic spread = spreadOf(coordinate);
      // Work in units of each coordinate's full range.
      const auto &rank = ranks[coordinate];
      const auto &points = sorted[coordinate];
      const auto count = [](std::size_t n) { return math::Dyadic(static_cast<std::int64_t>(n)); };
      const Share relative =
          spread == math::Dyadic() && !rank.empty()
              ? Share{.part = count(rank[points[end - 1]] - rank[points[begin]]), .whole = count(fullRank[coordinate])}
          : spread == math::Dyadic()        ? Share{.part = math::Dyadic(0), .whole = math::Dyadic(1)}
          : fullSpread[coordinate].finite() ? Share{.part = spread, .whole = fullSpread[coordinate]}
          : spread.finite()                 ? Share{.part = math::Dyadic(0), .whole = math::Dyadic(1)}
                                            : Share{.part = math::Dyadic(1), .whole = math::Dyadic(2)};
      if (relative.above(largestSpread)) {
        largestSpread = relative;
        axis = coordinate;
      }
    }
    if (matchingAlpha_) {
      for (const auto ordered : {alphaAxis, oppositeAxis}) {
        const auto &points = sorted[ordered];
        const auto &rank = ranks[ordered];
        if (!points.empty() &&
            (spreadOf(ordered) > math::Dyadic() || (!rank.empty() && rank[points[end - 1]] != rank[points[begin]]))) {
          axis = ordered;
          break;
        }
      }
    }
    const auto middle = std::midpoint(begin, end);
    const auto median = sorted[axis][middle];
    for (const auto coordinate : varying) {
      if (coordinate == axis) {
        continue;
      }
      const auto points = llvm::MutableArrayRef(sorted[coordinate]).slice(begin, end - begin);
      auto first = partitioned.begin();
      auto second = first + static_cast<std::ptrdiff_t>(middle - begin);
      for (const auto point : points) {
        if (places[axis][point] < places[axis][median]) {
          *first++ = point;
        } else {
          *second++ = point;
        }
      }
      llvm::copy(llvm::ArrayRef(partitioned).take_front(points.size()), points.begin());
    }
    const auto child = tree.size();
    node.firstChild = child;
    tree.resize(child + 2);
    pending.push_back({.begin = middle, .end = end, .node = child + 1});
    pending.push_back({.begin = begin, .end = middle, .node = child});
  }
  // Parents precede both children. The same partition now carries the
  // lower endpoints for dominator search and the upper ones for removal.
  for (auto &node : llvm::reverse(tree)) {
    if (!node.label) {
      const auto &left = tree[node.firstChild].box;
      const auto &right = tree[node.firstChild + 1].box;
      node.box = unite(left, right);
    }
  }
  return tree;
}

std::optional<math::Dyadic> PriceIndex::pointAlpha(const Box &box) {
  const auto axis = static_cast<std::size_t>(Dimension::alpha);
  const math::Dyadic &value = box.lower[axis];
  return value.finite() && value == box.upper[axis] ? std::optional(value) : std::nullopt;
}

PriceIndex::Blocks &PriceIndex::blocksOf(const Box &box) {
  if (matchingAlpha_) {
    if (const auto point = pointAlpha(box)) {
      return byAlpha_.try_emplace(*point).first->second;
    }
  }
  return blocks_;
}

std::size_t PriceIndex::carried(std::size_t insertions) {
  return insertions == 0 ? 0 : std::size_t{1} << static_cast<std::size_t>(std::countr_zero(insertions + 1));
}

bool PriceIndex::repackDue(std::size_t insertions, std::size_t live) { return insertions - live >= live; }

void PriceIndex::repack(Blocks &blocks) {
  // Compact only this set of trees when half of its insertions have been
  // removed. An update for one alpha does not rebuild a different alpha.
  llvm::SmallVector<std::size_t, 0> labels;
  for (const auto &tree : blocks.trees) {
    for (const auto &node : tree) {
      if (node.label && live_.contains(*node.label)) {
        labels.push_back(*node.label);
      }
    }
  }
  blocks.insertions = labels.size();
  blocks.trees.clear();
  if (labels.size() == 1) {
    blocks.onlyLabel = labels.front();
    return;
  }
  blocks.trees.resize(std::bit_width(blocks.insertions));
  for (const auto bit : llvm::seq(blocks.trees.size())) {
    const auto size = std::size_t{1} << bit;
    if ((blocks.insertions & size) != 0) {
      const auto part = llvm::ArrayRef(labels).take_back(size);
      blocks.trees[bit] = build(part);
      labels.resize(labels.size() - size);
    }
  }
}

void PriceIndex::insert(Blocks &blocks, std::size_t label) {
  ++blocks.live;
  if (blocks.insertions++ == 0) {
    blocks.onlyLabel = label;
    return;
  }
  // Carry equally sized blocks into the next position.
  const auto cleared = static_cast<std::size_t>(std::countr_zero(blocks.insertions));
  llvm::SmallVector<std::size_t> labels{label};
  if (blocks.onlyLabel) {
    labels.push_back(*blocks.onlyLabel);
    blocks.onlyLabel.reset();
  } else {
    for (auto &tree : llvm::MutableArrayRef(blocks.trees).take_front(cleared)) {
      for (const auto &node : tree) {
        if (node.label && live_.contains(*node.label)) {
          labels.push_back(*node.label);
        }
      }
      tree = {};
    }
  }
  blocks.trees.resize(std::max(blocks.trees.size(), cleared + 1));
  blocks.trees[cleared] = build(labels);
}

void PriceIndex::retire(Blocks &blocks) {
  if (--blocks.live == 0) {
    blocks = {};
  } else if (repackDue(blocks.insertions, blocks.live)) {
    repack(blocks);
  }
}

bool PriceIndex::chargeBuild(std::size_t labels) {
  if (!prices_.exact().context().spend_ops(math::SaturatingCount(labels), "rebuilding the exact selection index")) {
    return false;
  }
  prices_.work().indexVisits += labels;
  return true;
}

std::expected<std::optional<std::size_t>, math::Error> PriceIndex::offer(std::size_t label, ReadPrice read) {
  const Price &candidate = read(label);
  std::optional<std::size_t> equal;
  const auto coveredBy = [&](std::size_t other) {
    const Price &held = read(other);
    if (prices_.samePrice(held, candidate)) {
      equal = other;
      return true;
    }
    // Keep distinct full ties available for the publication's content comparison.
    return prices_.covers(held, candidate, atRoot_, fewestGates_, substitution_) &&
           (!atRoot_ || !prices_.covers(candidate, held, true, fewestGates_));
  };
  const auto removes = [&](std::size_t other) {
    const Price &held = read(other);
    return prices_.covers(candidate, held, atRoot_, fewestGates_, substitution_) &&
           (!atRoot_ || !prices_.covers(held, candidate, true, fewestGates_));
  };
  const auto retained = retain(label, candidate, coveredBy, removes);
  if (const auto &stop = prices_.exact().context().meter_refusal()) {
    return std::unexpected(*stop);
  }
  return retained ? std::nullopt : equal;
}

std::optional<llvm::SmallVector<std::size_t>> PriceIndex::retain(std::size_t label, const Price &price, Visit coveredBy,
                                                                 Visit removes, std::size_t componentSteps) {
  const math::Context &context = prices_.exact().context();
  Box box = boxOf(price, componentSteps);
  const auto candidatePoint = matchingAlpha_ ? pointAlpha(box) : std::nullopt;
  // A matching asker's member in the general trees whose alpha is closed is grouped by its exact value.
  const bool groupable = matchingAlpha_ && !candidatePoint && price.alphaBounds && price.alpha != math::XId{};
  const GroupPlace mine = groupable ? place(price.alpha) : GroupPlace{};
  const GroupedQuery query{.own = mine.found ? &mine.at->second : nullptr, .placed = mine.placed};
  if (walk(box, true, coveredBy, matchingAlpha_, query) || context.meter_refused()) {
    return std::nullopt;
  }
  llvm::SmallVector<std::size_t> removed;
  (void)walk(
      box, false,
      [&](std::size_t other) {
        if (removes(other)) {
          removed.push_back(other);
        }
        return false;
      },
      matchingAlpha_, query);
  if (context.meter_refused()) {
    return std::nullopt;
  }
  // Where each removed member leaves from: its trees (a point alpha's bucket, else the general trees), a bucket it
  // empties (dropped, unless the candidate goes there) and its group.
  struct Leaving {
    std::size_t label;
    Blocks *blocks;
    std::map<math::Dyadic, Blocks>::iterator bucket;
    std::optional<Groups::iterator> group;
  };
  llvm::SmallVector<Leaving> leaving;
  for (const auto other : removed) {
    const Member &member = live_.find(other)->second;
    const auto point = matchingAlpha_ ? pointAlpha(member.box) : std::nullopt;
    const auto bucket = point ? byAlpha_.find(*point) : byAlpha_.end();
    leaving.push_back({.label = other,
                       .blocks = bucket == byAlpha_.end() ? &blocks_ : &bucket->second,
                       .bucket = point != candidatePoint ? bucket : byAlpha_.end(),
                       .group = member.group});
  }
  // The members the rebuilds place, counted on the trees as each removal and the insertion leave them, and charged
  // before any of them is made.
  llvm::DenseMap<const Blocks *, std::pair<std::size_t, std::size_t>> after; // insertions, live
  const auto planned = [&](const Blocks &blocks) -> std::pair<std::size_t, std::size_t> & {
    return after.try_emplace(&blocks, blocks.insertions, blocks.live).first->second;
  };
  std::size_t placed = 0;
  const auto leaves = [&](const Blocks &blocks) {
    auto &[insertions, live] = planned(blocks);
    if (--live == 0) {
      insertions = 0;
    } else if (repackDue(insertions, live)) {
      placed += insertions;
      insertions = live;
    }
  };
  const auto arrives = [&](const Blocks &blocks) {
    auto &[insertions, live] = planned(blocks);
    placed += carried(insertions);
    ++insertions;
    ++live;
  };
  for (const Leaving &member : leaving) {
    leaves(*member.blocks);
    if (member.group) {
      leaves((*member.group)->second);
    }
  }
  const auto bucket = candidatePoint ? byAlpha_.find(*candidatePoint) : byAlpha_.end();
  if (!candidatePoint) {
    arrives(blocks_);
  } else if (bucket != byAlpha_.end()) {
    arrives(bucket->second);
  }
  if (mine.found) {
    arrives(mine.at->second);
  }
  if (placed != 0 && !chargeBuild(placed)) {
    return std::nullopt;
  }
  for (const Leaving &member : leaving) {
    live_.erase(member.label);
    if (member.group) {
      retire((*member.group)->second);
      if ((*member.group)->second.live == 0) {
        exactAlphas_.erase(*member.group);
      }
    }
    if (member.bucket != byAlpha_.end() && member.blocks->live == 1) {
      byAlpha_.erase(member.bucket);
    } else {
      retire(*member.blocks);
    }
  }
  // Its group: the one holding its value, or a new one where its place is decided (placed again: a removal can have
  // emptied the group it had).
  std::optional<Groups::iterator> group;
  if (groupable) {
    const GroupPlace where = place(price.alpha);
    if (where.found) {
      group = where.at;
    } else if (where.placed) {
      group = exactAlphas_.insert(where.at, {price.alpha, Blocks{}}); // between the values its search decided
    }
  }
  box.ungrouped = !group;
  live_.try_emplace(label, Member{.box = box, .group = group});
  insert(blocksOf(box), label);
  if (group) {
    insert((*group)->second, label);
  }
  return removed;
}

llvm::SmallVector<std::size_t> PriceIndex::kept() const {
  llvm::SmallVector<std::size_t> out;
  for (const auto &entry : live_) {
    out.push_back(entry.first);
  }
  marble::sort(out);
  return out;
}

} // namespace marble::select::exact_selection
