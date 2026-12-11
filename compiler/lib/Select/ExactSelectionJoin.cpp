#include "ExactSelectionBounds.h"

#include <bit>
#include <limits>

#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
OperandBoxes::OperandBoxes(TargetPricing &prices, const OptionRequest &request, bool excludeZero) {
  const auto base = std::bit_ceil(request.kept.size());
  boxes_.resize(2 * base);
  const math::OpenIntegers counts(prices.exact());
  struct Ordered {
    std::size_t label;
    math::Dyadic cost;
    math::Dyadic alpha;
    std::size_t position;
  };
  llvm::SmallVector<Ordered> ordered;
  for (const auto [position, label] : llvm::enumerate(request.kept)) {
    const auto &price = request.options[label].price;
    if (!excludeZero || !price.zero) {
      ordered.push_back({.label = label,
                         .cost = countPlace(prices.exact(), price.cost).value_or(math::Dyadic::infinity()),
                         .alpha = price.alphaBounds ? price.alphaBounds->first : math::Dyadic::negative_infinity(),
                         .position = position});
    }
  }
  marble::sort(ordered, [](const Ordered &left, const Ordered &right) {
    // Prefer boxes with similar resource floors even when every cost is tied.
    return std::tie(left.cost, left.alpha, left.position) < std::tie(right.cost, right.alpha, right.position);
  });
  for (const auto [index, item] : llvm::enumerate(ordered)) {
    leaves_.push_back(item.label);
    boxes_[base + index] = {.floor = request.options[item.label].price, .members = 1, .first = index};
  }
  for (std::size_t end = base; end > 1; --end) {
    const std::size_t id = end - 1;
    const Box &left = boxes_[2 * id];
    const Box &right = boxes_[2 * id + 1];
    if (right.members != 0) {
      boxes_[id] = {.floor = prices.lowerEnvelope(left.floor, right.floor),
                    .members = left.members + right.members,
                    .first = left.first};
    } else {
      boxes_[id] = left;
    }
  }
}

namespace {

const OperandBoxes &finalizedBoxes(TargetPricing &prices, const OptionRequest &request, bool excludeZero) {
  auto &boxes = request.operandBoxes[static_cast<std::size_t>(excludeZero)];
  if (!boxes) {
    boxes = std::make_unique<OperandBoxes>(prices, request, excludeZero);
  }
  return *boxes;
}

} // namespace

std::expected<void, math::Error> visitUncoveredPairs(TargetPricing &prices, const OptionRequest &left,
                                                     const OptionRequest &right, const Stage &stage,
                                                     llvm::function_ref<bool(const Price &)> beaten, PairOffer offer) {
  if (left.kept.empty() || right.kept.empty()) {
    return {};
  }
  const bool sum = stage.op == Op::add;
  const auto dataWidth = prices.lowerDataWidth(stage);
  const auto &leftBoxes = finalizedBoxes(prices, left, sum);
  const auto &rightBoxes = finalizedBoxes(prices, right, sum);
  llvm::SmallVector<std::pair<std::size_t, std::size_t>> pending{{1, 1}};
  while (!pending.empty()) {
    MARBLE_RETURN_IF_ERROR(
        prices.exact().context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds"));
    const auto [a, b] = pending.pop_back_val();
    const auto &leftBox = leftBoxes[a];
    const auto &rightBox = rightBoxes[b];
    if (leftBox.members == 0 || rightBox.members == 0) {
      continue;
    }
    if (beaten(prices.joinFloor(leftBox.floor, rightBox.floor, stage.op, dataWidth))) {
      prices.work().bounds += leftBox.members * rightBox.members;
      continue;
    }
    if (leftBox.members == 1 && rightBox.members == 1) {
      MARBLE_RETURN_IF_ERROR(offer(leftBoxes.leaf(a), rightBoxes.leaf(b)));
    } else if (leftBox.members >= rightBox.members) {
      pending.emplace_back(2 * a + 1, b);
      pending.emplace_back(2 * a, b);
    } else {
      pending.emplace_back(a, 2 * b + 1);
      pending.emplace_back(a, 2 * b);
    }
  }
  return {};
}

std::expected<std::size_t, math::Error> ArrivedOperands::append(TargetPricing &prices, std::size_t label,
                                                                std::size_t arrival, std::size_t steps,
                                                                PriceIndex::ReadPrice read) {
  const auto leaf = boxes_.size();
  boxes_.push_back({.firstArrival = arrival,
                    .lastArrival = arrival,
                    .live = 1,
                    .zeroes = static_cast<std::size_t>(read(label).zero),
                    .leastSteps = steps,
                    .mostSteps = steps,
                    .label = label});
  auto carry = leaf;
  for (auto &slot : blocks_) {
    if (!slot) {
      slot = carry;
      return leaf;
    }
    MARBLE_RETURN_IF_ERROR(
        prices.exact().context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds"));
    const auto older = *slot;
    const auto root = boxes_.size();
    const auto &left = boxes_[older];
    const auto &right = boxes_[carry];
    const auto priceOf = [&](const Box &box) -> const Price & {
      return box.label ? read(*box.label) : floors_[box.floor];
    };
    const auto joined = Box{.firstArrival = left.firstArrival,
                            .lastArrival = right.lastArrival,
                            .live = left.live + right.live,
                            .zeroes = left.zeroes + right.zeroes,
                            .leastSteps = std::min(left.leastSteps, right.leastSteps),
                            .mostSteps = std::max(left.mostSteps, right.mostSteps),
                            .children = {older, carry},
                            .floor = floors_.size()};
    floors_.push_back(prices.lowerEnvelope(priceOf(left), priceOf(right)));
    boxes_[older].parent = root;
    boxes_[carry].parent = root;
    boxes_.push_back(joined);
    slot.reset();
    carry = root;
  }
  blocks_.push_back(carry);
  return leaf;
}

void ArrivedOperands::erase(std::size_t leaf, bool zero) {
  // Keep the floor as a lower bound on the remaining operands. Only
  // membership and the number of eligible pairs change on removal.
  for (auto current = std::optional(leaf); current;) {
    auto &box = boxes_[*current];
    --box.live;
    box.zeroes -= static_cast<std::size_t>(zero);
    current = box.parent;
  }
}

std::expected<void, math::Error> ArrivedOperands::visit(TargetPricing &prices, std::size_t through,
                                                        std::size_t available, std::optional<bool> needsZero, Skip skip,
                                                        Visit accept) const {
  llvm::SmallVector<std::size_t> pending;
  for (const auto root : blocks_) {
    if (root) {
      pending.push_back(*root);
    }
  }
  const auto countPairs = [&](std::size_t pairs) {
    auto &capacity = prices.work().pairCapacity;
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    capacity = (math::SaturatingCount(capacity) + math::SaturatingCount(pairs)).atMost(maximum).value_or(maximum);
  };
  while (!pending.empty()) {
    const auto &box = boxes_[pending.pop_back_val()];
    const auto eligible = needsZero ? (*needsZero ? box.zeroes : box.live - box.zeroes) : box.live;
    if (eligible == 0 || box.firstArrival > through || box.leastSteps > available) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(
        prices.exact().context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds"));
    if (box.label) {
      countPairs(1);
      MARBLE_RETURN_IF_ERROR(accept(*box.label));
    } else if (box.lastArrival <= through && box.mostSteps <= available &&
               skip(floors_[box.floor], box.leastSteps, eligible)) {
      countPairs(eligible);
    } else {
      pending.push_back(box.children[1]);
      pending.push_back(box.children[0]);
    }
  }
  return {};
}

} // namespace marble::select::exact_selection
