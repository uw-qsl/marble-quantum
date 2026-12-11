#include "ExactSelectionBounds.h"

#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
namespace {

using RequestId = std::size_t;
using RequestKey = std::tuple<StageId, unsigned, unsigned>;

struct Reader {
  RequestId request;
  std::size_t side;
  bool bypass;
};

struct Option {
  Label label;
  std::size_t arrival;
  bool kept = true;
  std::optional<std::size_t> arrivalBox{};
};

struct Request {
  StageId stage;
  Controls controls;
  std::size_t available;
  Substitution substitution;
  bool seeded = false;
  llvm::SmallVector<Reader, 2> readers{};
  llvm::SmallVector<std::optional<RequestId>, 2> inputs{};
  std::array<std::optional<RequestId>, 2> bypass{};
  llvm::SmallVector<Option, 0> options{};
  std::unique_ptr<PriceIndex> index{};
  std::unique_ptr<ArrivedOperands> arrived{};
};

struct Arrival {
  RequestId request;
  std::size_t option;
};

class CyclicSelection {
public:
  CyclicSelection(const Plan &plan, Combine &combine, TargetPricing &prices, compiler::ExactSelection mode,
                  bool fewestGates, const CycleFacts &facts, const SelectionReadings &readings, bool rootOrder)
      : plan_(plan), combine_(combine), prices_(prices), mode_(mode), fewestGates_(fewestGates), facts_(facts),
        readings_(readings), rootOrder_(rootOrder) {}

  std::expected<llvm::SmallVector<Labels, 0>, math::Error> run(llvm::ArrayRef<CycleEntry> entries);

private:
  [[nodiscard]] std::size_t limit(const Stage &stage) const {
    return stage.component ? plan_.componentStepLimits[*stage.component] : 0;
  }
  [[nodiscard]] const Stage &stage(RequestId request) const { return plan_.stages[requests_[request].stage]; }
  [[nodiscard]] std::optional<std::size_t> availableFor(RequestId request, StageId operand) const;
  RequestId ask(StageId stage, Controls controls, std::size_t available);
  std::expected<void, math::Error> askForInputs(RequestId request);
  bool alternativeIsDead(RequestId request, StageId alternative);
  std::expected<void, math::Error> seed(RequestId request);
  std::expected<void, math::Error> keep(RequestId request, Label label);
  std::expected<void, math::Error> appendArrival(Request &request, std::size_t option);
  std::expected<void, math::Error> accept(Reader reader, const Option &value);
  std::expected<void, math::Error> join(Reader reader, const Option &value, const Option &other);
  std::expected<Labels, math::Error> collect(RequestId request);
  [[nodiscard]] std::size_t operandSteps(RequestId request, RequestId input, std::size_t steps) const;

  const Plan &plan_;
  Combine &combine_;
  TargetPricing &prices_;
  compiler::ExactSelection mode_;
  bool fewestGates_;
  llvm::DenseMap<RequestKey, RequestId> named_;
  llvm::SmallVector<Request, 0> requests_;
  llvm::SmallVector<RequestId, 0> pending_;
  llvm::SmallVector<Arrival, 0> arrivals_;
  const CycleFacts &facts_;
  const SelectionReadings &readings_;
  bool rootOrder_;
  bool rootSettingHasNoReaders_ = false;
  bool propagating_ = false;
};

std::optional<std::size_t> CyclicSelection::availableFor(RequestId request, StageId operand) const {
  const auto &parent = stage(request);
  const auto &child = plan_.stages[operand];
  if (parent.component != child.component) {
    return limit(child);
  }
  const auto available = requests_[request].available;
  if (!takesComponentStep(parent, child)) {
    return available;
  }
  return available == 0 ? std::nullopt : std::optional(available - 1);
}

RequestId CyclicSelection::ask(StageId stageId, Controls incoming, std::size_t available) {
  const auto controls = readings_.observed(stageId, incoming);
  const auto [entry, inserted] =
      named_.try_emplace(RequestKey{stageId, controls.extra, controls.branches}, requests_.size());
  const auto request = entry->second;
  if (inserted) {
    // Each ordinary sum above an active operand added one control. Up to four
    // of its rotations can change class when the operand's alpha changes.
    const auto slots = std::uint64_t{4} * controls.extra;
    requests_.push_back({.stage = stageId,
                         .controls = controls,
                         .available = available,
                         .substitution = {.prepareSlack = prices_.prepareSlack(slots),
                                          .alphaMayVanish = facts_.alphaMayVanish[stageId],
                                          // An insensitive price can be shared by callers with different
                                          // amounts of preparation. Equal alphas substitute in all of them.
                                          .readsAlpha = !readings_.controls[stageId].extra}});
    pending_.push_back(request);
  } else if (available > requests_[request].available) {
    requests_[request].available = available;
    pending_.push_back(request);
  }
  return request;
}

bool CyclicSelection::alternativeIsDead(RequestId request, StageId alternative) {
  const bool rootOnly = request == 0 && rootOrder_ && rootSettingHasNoReaders_;
  const auto &setting = requests_[request].substitution;
  if (!combine_.boundSums || (!rootOnly && setting.alphaMayVanish)) {
    return false;
  }
  const auto &floor = facts_.floors[alternative];
  for (const auto &option : requests_[request].options) {
    if (!option.kept || option.label.componentSteps != 0) {
      continue;
    }
    const auto &price = option.label.price;
    if (rootOnly ? prices_.strictlyBeatsBound(price, floor, fewestGates_)
                 : prices_.strictlyBeatsPartBound(price, floor, fewestGates_, setting)) {
      ++prices_.work().bounds;
      return true;
    }
  }
  return false;
}

std::expected<void, math::Error> CyclicSelection::askForInputs(RequestId request) {
  if (!requests_[request].seeded) {
    MARBLE_RETURN_IF_ERROR(seed(request));
    requests_[request].seeded = true;
  }
  const auto &node = stage(request);
  const auto controls = requests_[request].controls;
  const auto read = [&](StageId operand, std::size_t side, bool bypass, Controls setting, std::size_t available) {
    const auto input = ask(operand, setting, available);
    auto &source = bypass ? requests_[request].bypass[side] : requests_[request].inputs[side];
    if (!source) {
      requests_[input].readers.push_back({.request = request, .side = side, .bypass = bypass});
      source = input;
    }
  };
  requests_[request].inputs.resize(node.operands.size());
  for (const auto [side, operand] : llvm::enumerate(node.operands)) {
    const auto available = availableFor(request, operand);
    if (available && *available >= facts_.leastSteps[operand] &&
        !(node.component && node.op == Op::leaf && plan_.stages[operand].component == node.component &&
          alternativeIsDead(request, operand))) {
      read(operand, side, false, controlsOf(node, side, controls), *available);
      if (node.op == Op::add && facts_.mayBeZero[node.operands[1 - side]]) {
        read(operand, side, true, controls, *available);
      }
    }
  }
  return {};
}

llvm::SmallVector<bool, 0> possibleZeroes(TargetPricing &prices, const Plan &plan) {
  llvm::SmallVector<llvm::SmallVector<StageId, 2>, 0> readers(plan.stages.size());
  llvm::SmallVector<bool, 0> mayBeZero(plan.stages.size());
  llvm::SmallVector<StageId> pending;
  for (const auto [id, node] : llvm::enumerate(plan.stages)) {
    for (const auto operand : node.operands) {
      readers[operand].push_back(id);
    }
    const auto offerMayBeZero = [&](const RealizationRef &offer) { return prices.mayBeZero(*offer); };
    bool possible = llvm::any_of(node.offers, offerMayBeZero) || llvm::any_of(node.written, offerMayBeZero);
    if (node.op == Op::scale || node.op == Op::sum) {
      const auto factor = prices.factorAt(node);
      possible |= !factor || prices.exact().is_zero(*factor) != math::Truth::no;
    }
    if (possible) {
      mayBeZero[id] = true;
      pending.push_back(id);
    }
  }
  while (!pending.empty()) {
    for (const auto reader : readers[pending.pop_back_val()]) {
      if (mayBeZero[reader]) {
        continue;
      }
      const auto &node = plan.stages[reader];
      if (node.op != Op::add || llvm::all_of(node.operands, [&](StageId part) { return mayBeZero[part]; })) {
        mayBeZero[reader] = true;
        pending.push_back(reader);
      }
    }
  }
  return mayBeZero;
}

// Above a positive encoding, only a product with a zero operand or a
// scale by zero can erase its alpha advantage. Propagate that possibility
// through the plan once, including to uses entering at other settings.
llvm::SmallVector<bool, 0> possibleAlphaLoss(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<bool> mayBeZero) {
  llvm::SmallVector<bool, 0> result(plan.stages.size(), false);
  llvm::SmallVector<StageId> pending;
  const auto mark = [&](StageId stage) {
    if (!result[stage]) {
      result[stage] = true;
      pending.push_back(stage);
    }
  };
  for (const auto &node : plan.stages) {
    if (node.op == Op::matmul || node.op == Op::kron) {
      for (const auto [side, operand] : llvm::enumerate(node.operands)) {
        if (mayBeZero[node.operands[1 - side]]) {
          mark(operand);
        }
      }
    }
    if (node.op == Op::scale || node.op == Op::sum) {
      const auto factor = prices.factorAt(node);
      if (!factor || prices.exact().is_zero(*factor) != math::Truth::no) {
        mark(node.operands.front());
      }
    }
  }
  while (!pending.empty()) {
    for (const auto operand : plan.stages[pending.pop_back_val()].operands) {
      mark(operand);
    }
  }
  return result;
}

std::expected<void, math::Error> CyclicSelection::seed(RequestId request) {
  const auto &node = stage(request);
  const auto add = [&](llvm::ArrayRef<RealizationRef> offers, std::size_t steps) -> std::expected<void, math::Error> {
    for (const auto &offer : offers) {
      MARBLE_TRY(priced, prices_.price(offer, requests_[request].controls));
      if (priced) {
        MARBLE_RETURN_IF_ERROR(
            keep(request, {.realization = priced->realization, .price = priced->price, .componentSteps = steps}));
      }
    }
    return {};
  };
  MARBLE_RETURN_IF_ERROR(add(node.offers, 0));
  // The written choice is an additional complete derivation. Any extension of
  // it that fits the bounded space is already built by the ordinary joins.
  return add(node.written, node.component ? limit(node) + 1 : 0);
}

std::expected<void, math::Error> CyclicSelection::keep(RequestId request, Label label) {
  const auto &node = stage(request);
  if (!fewestGates_ && node.component && node.op == Op::leaf) {
    prices_.noteCycleClass(*label.realization, node.cls);
  }
  auto &current = requests_[request];
  auto &options = current.options;
  const auto &setting = requests_[request].substitution;
  const auto covers = [&](const Label &left, const Label &right) {
    if (left.componentSteps > right.componentSteps) {
      return false;
    }
    if (prices_.samePrice(left.price, right.price)) {
      return prices_.content().compare(*left.realization, *right.realization) <= 0;
    }
    return prices_.covers(left, right, false, fewestGates_, setting);
  };
  if (!current.index) {
    current.index = std::make_unique<PriceIndex>(prices_, false, fewestGates_, setting);
  }
  const auto coveredBy = [&](std::size_t index) { return covers(options[index].label, label); };
  const auto removes = [&](std::size_t index) { return covers(label, options[index].label); };
  const auto index = options.size();
  const auto removedLabels = current.index->retain(index, label.price, coveredBy, removes, label.componentSteps);
  if (removedLabels) {
    for (const auto removedLabel : *removedLabels) {
      auto &removed = options[removedLabel];
      removed.kept = false;
      if (removed.arrivalBox) {
        current.arrived->erase(*removed.arrivalBox, removed.label.price.zero);
      }
      removed.label.realization.reset();
    }
    arrivals_.push_back({.request = request, .option = index});
    options.push_back({.label = std::move(label), .arrival = arrivals_.size()});
  }
  if (const auto &stop = combine_.exact.context().meter_refusal()) {
    return std::unexpected(*stop);
  }
  if (!removedLabels) {
    return {};
  }
  if (propagating_) {
    MARBLE_RETURN_IF_ERROR(appendArrival(current, index));
  }
  ++prices_.work().labels;
  return {};
}

std::expected<void, math::Error> CyclicSelection::appendArrival(Request &request, std::size_t label) {
  if (request.arrived) {
    auto &option = request.options[label];
    const auto read = [&](std::size_t index) -> const Price & { return request.options[index].label.price; };
    MARBLE_TRY(box, request.arrived->append(prices_, label, option.arrival, option.label.componentSteps, read));
    option.arrivalBox = box;
  }
  return {};
}

std::size_t CyclicSelection::operandSteps(RequestId request, RequestId input, std::size_t steps) const {
  return stage(request).component == stage(input).component
             ? steps + static_cast<std::size_t>(takesComponentStep(stage(request), stage(input)))
             : 0;
}

std::expected<void, math::Error> CyclicSelection::join(Reader reader, const Option &value, const Option &other) {
  const auto &[request, side, bypass] = reader;
  const auto &current = requests_[request];
  const auto source = bypass ? current.bypass[side] : current.inputs[side];
  const auto steps = std::max(operandSteps(request, *source, value.label.componentSteps),
                              operandSteps(request, *current.inputs[1 - side], other.label.componentSteps));
  if (bypass) {
    return keep(request, {.realization = value.label.realization, .price = value.label.price, .componentSteps = steps});
  }
  MARBLE_RETURN_IF_ERROR(combine_.exact.context().spend_ops(math::SaturatingCount(1), "pricing exact selection joins"));
  ++prices_.work().pairOffers;
  const auto &shape = *readings_.joins[current.stage];
  const auto &left = side == 0 ? value.label : other.label;
  const auto &right = side == 0 ? other.label : value.label;
  auto made = withOrdinaryOperands(shape, {left.realization, right.realization});
  Price price;
  MARBLE_ASSIGN_OR_RETURN(price, prices_.pricePair(shape, {&left.price, &right.price}, current.controls));
  return keep(request, {.realization = std::move(made), .price = std::move(price), .componentSteps = steps});
}

std::expected<void, math::Error> CyclicSelection::accept(Reader reader, const Option &value) {
  const auto &[request, side, bypass] = reader;
  const auto &current = requests_[request];
  const auto &node = stage(request);
  const auto input = bypass ? current.bypass[side] : current.inputs[side];
  const auto steps = operandSteps(request, *input, value.label.componentSteps);
  if (steps > current.available) {
    return {};
  }
  if (node.op == Op::leaf) {
    return keep(request, {.realization = value.label.realization, .price = value.label.price, .componentSteps = steps});
  }
  if (current.inputs.size() == 1) {
    const auto &shape = *readings_.joins[current.stage];
    auto made = withOrdinaryOperands(shape, {value.label.realization});
    Price price;
    MARBLE_ASSIGN_OR_RETURN(price, prices_.pricePair(shape, {&value.label.price}, current.controls));
    return keep(request, {.realization = std::move(made), .price = std::move(price), .componentSteps = steps});
  }
  const auto sibling = [&](std::optional<RequestId> other, std::optional<bool> needsZero,
                           bool skipSecond) -> std::expected<void, math::Error> {
    if (!other) {
      return {};
    }
    const auto &sibling = requests_[*other];
    auto available = std::numeric_limits<std::size_t>::max();
    if (node.component == stage(*other).component) {
      const auto edge = operandSteps(request, *other, 0);
      if (edge > current.available) {
        return {};
      }
      available = current.available - edge;
    }
    const bool active = !bypass && (node.op != Op::add || !value.label.price.zero);
    const bool admitsWitness =
        !current.substitution.readsAlpha && (fewestGates_ || !current.substitution.alphaMayVanish);
    const auto skip = [&](const Price &otherFloor, std::size_t leastSteps, std::size_t pairs) {
      if (!combine_.boundSums || !active || !current.index) {
        return false;
      }
      const auto pairSteps = std::max(steps, operandSteps(request, *other, leastSteps));
      const auto &own = value.label.price;
      const bool positive =
          node.op == Op::add ? own.positive || otherFloor.positive : own.positive && otherFloor.positive;
      if (!admitsWitness || !positive) {
        return false;
      }
      const Price floor = prices_.joinFloor(side == 0 ? own : otherFloor, side == 0 ? otherFloor : own, node.op,
                                            prices_.lowerDataWidth(node));
      const auto better = [&](std::size_t index) {
        const auto &held = current.options[index].label;
        return held.componentSteps <= pairSteps &&
               prices_.strictlyBeatsPartBound(held.price, floor, fewestGates_, current.substitution);
      };
      if (!current.index->findDominator(floor, better, pairSteps)) {
        return false;
      }
      prices_.work().bounds += pairs;
      return true;
    };
    const auto match = [&](std::size_t index) -> std::expected<void, math::Error> {
      const auto &option = sibling.options[index];
      if (!active) {
        const auto bypassSide = bypass ? side : 1 - side;
        return join({.request = request, .side = bypassSide, .bypass = true}, bypass ? value : option,
                    bypass ? option : value);
      }
      if (skip(option.label.price, option.label.componentSteps, 1)) {
        return {};
      }
      return join(reader, value, option);
    };
    return sibling.arrived->visit(prices_, value.arrival - static_cast<std::size_t>(skipSecond), available, needsZero,
                                  skip, match);
  };
  if (node.op == Op::add && !bypass && value.label.price.zero) {
    // A zero operand makes the other operand's original control setting relevant.
    return sibling(current.bypass[1 - side], std::nullopt, false);
  }
  return sibling(current.inputs[1 - side], node.op == Op::add ? std::optional(bypass) : std::nullopt,
                 side == 1 && !bypass);
}

std::expected<llvm::SmallVector<Labels, 0>, math::Error> CyclicSelection::run(llvm::ArrayRef<CycleEntry> entries) {
  // Extra controls never decrease on descent. The root's plain request can be
  // covered at the root order when all its own uses add at least one control.
  rootSettingHasNoReaders_ = rootOrder_ && llvm::all_of(plan_.stages, [&](const Stage &node) {
                               if (!llvm::is_contained(node.operands, entries.front().stage)) {
                                 return true;
                               }
                               return node.op == Op::add && llvm::none_of(node.operands, [&](StageId operand) {
                                        return facts_.mayBeZero[operand];
                                      });
                             });
  llvm::SmallVector<RequestId> roots;
  for (const auto &entry : entries) {
    roots.push_back(ask(entry.stage, entry.controls, limit(plan_.stages[entry.stage])));
  }
  while (!pending_.empty()) {
    MARBLE_RETURN_IF_ERROR(
        combine_.exact.context().spend_ops(math::SaturatingCount(1), "visiting exact selection states"));
    MARBLE_RETURN_IF_ERROR(askForInputs(pending_.pop_back_val()));
  }
  prices_.work().states += requests_.size();
  if (mode_ == compiler::ExactSelection::reverse) {
    std::ranges::reverse(arrivals_);
  } else if (mode_ == compiler::ExactSelection::shuffle) {
    marble::sort(arrivals_, [&](const Arrival &left, const Arrival &right) {
      constexpr unsigned seed = 29;
      const auto key = [&](const Arrival &arrival) {
        const auto position = requests_[arrival.request].options[arrival.option].arrival;
        return std::pair(static_cast<std::size_t>(llvm::hash_combine(seed, position)), position);
      };
      return key(left) < key(right);
    });
  }
  for (auto &request : requests_) {
    if (llvm::any_of(request.readers, [&](Reader reader) {
          const auto &parent = stage(reader.request);
          return parent.op != Op::leaf && parent.operands.size() == 2;
        })) {
      request.arrived = std::make_unique<ArrivedOperands>();
    }
  }
  for (const auto [position, arrival] : llvm::enumerate(arrivals_)) {
    auto &request = requests_[arrival.request];
    auto &option = request.options[arrival.option];
    option.arrival = position + 1;
    if (option.kept) {
      MARBLE_RETURN_IF_ERROR(appendArrival(request, arrival.option));
    }
  }
  propagating_ = true;
  std::size_t next = 0;
  while (next < arrivals_.size()) {
    const auto [request, option] = arrivals_[next++];
    if (requests_[request].options[option].kept) {
      // A reader can append another label to this request. Keep this arrival by value.
      const auto value = requests_[request].options[option];
      for (const Reader reader : requests_[request].readers) {
        MARBLE_RETURN_IF_ERROR(accept(reader, value));
      }
    }
  }
  llvm::SmallVector<Labels, 0> results;
  for (const auto root : roots) {
    auto labels = collect(root);
    if (!labels) {
      return std::unexpected(std::move(labels).error());
    }
    results.push_back(*std::move(labels));
  }
  return results;
}

std::expected<Labels, math::Error> CyclicSelection::collect(RequestId request) {
  auto &options = requests_[request].options;
  if (!rootOrder_) {
    Labels out;
    for (const auto &option : options) {
      if (option.kept) {
        out.push_back(option.label);
      }
    }
    return out;
  }
  PriceIndex published(prices_, true, fewestGates_);
  const auto priceOf = [&](std::size_t option) -> const Price & { return options[option].label.price; };
  for (const auto [index, option] : llvm::enumerate(options)) {
    if (!option.kept) {
      continue;
    }
    MARBLE_TRY(tie, published.offer(index, priceOf));
    if (tie && prices_.content().compare(*option.label.realization, *options[*tie].label.realization) < 0) {
      options[*tie].label.realization = option.label.realization;
    }
  }
  Labels out;
  for (const auto index : published.kept()) {
    out.push_back(std::move(options[index].label));
  }
  return out;
}

} // namespace

std::expected<CycleFacts, math::Error> analyzeCycles(TargetPricing &prices, const Plan &plan) {
  auto mayBeZero = possibleZeroes(prices, plan);
  auto floors = cycleFloors(prices, plan, mayBeZero);
  if (!floors) {
    return std::unexpected(std::move(floors).error());
  }
  auto alphaMayVanish = possibleAlphaLoss(prices, plan, mayBeZero);
  llvm::SmallVector<std::size_t, 0> leastSteps(plan.stages.size(), 0);
  for (const auto [id, node] : llvm::enumerate(plan.stages)) {
    if (!node.component) {
      continue;
    }
    if (node.op == Op::leaf) {
      for (const auto &written : node.written) {
        prices.noteCycleClass(*written, node.cls);
      }
    } else {
      for (const auto operand : node.operands) {
        const auto &child = plan.stages[operand];
        if (child.component == node.component) {
          const auto consumed = static_cast<std::size_t>(takesComponentStep(node, child));
          leastSteps[id] = std::max(leastSteps[id], consumed + leastSteps[operand]);
        }
      }
    }
  }
  return CycleFacts{.mayBeZero = std::move(mayBeZero),
                    .alphaMayVanish = std::move(alphaMayVanish),
                    .leastSteps = std::move(leastSteps),
                    .floors = *std::move(floors)};
}

std::expected<llvm::SmallVector<Labels, 0>, math::Error>
selectCyclic(const Plan &plan, Combine &combine, TargetPricing &prices, compiler::ExactSelection mode, bool fewestGates,
             llvm::ArrayRef<CycleEntry> entries, const CycleFacts &facts, const SelectionReadings &readings,
             bool rootOrder) {
  return CyclicSelection(plan, combine, prices, mode, fewestGates, facts, readings, rootOrder).run(entries);
}

} // namespace marble::select::exact_selection
