#include "ExactSelectionBounds.h"
#include "ExactSelectionSeeds.h"
#include "ExactSelectionTargetBounds.h"

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
namespace {

template <typename T> void varyOrder(llvm::SmallVectorImpl<T> &order, compiler::ExactSelection mode) {
  if (mode == compiler::ExactSelection::reverse) {
    std::ranges::reverse(order);
  } else if (mode == compiler::ExactSelection::shuffle) {
    // A fixed permutation of position indices makes the test independent of candidate addresses.
    constexpr unsigned seed = 29;
    llvm::SmallVector<std::pair<llvm::hash_code, std::size_t>> where;
    for (const auto [position, value] : llvm::enumerate(order)) {
      where.emplace_back(llvm::hash_combine(seed, position), position);
    }
    marble::sort(where, [](const auto &left, const auto &right) {
      return std::pair(static_cast<std::size_t>(left.first), left.second) <
             std::pair(static_cast<std::size_t>(right.first), right.second);
    });
    llvm::SmallVector<T> shuffled;
    for (const auto &place : where) {
      shuffled.push_back(std::move(order[place.second]));
    }
    std::ranges::move(shuffled, order.begin());
  }
}

using RequestKey = std::tuple<StageId, unsigned, unsigned>;

class SelectionRun {
public:
  SelectionRun(const Plan &plan, Combine &combine, const saturate::Seeded &seeded, TargetPricing &prices,
               compiler::ExactSelection mode, const SelectionReadings &readings, const CycleFacts *cycleFacts = nullptr,
               bool fewestGates = false)
      : plan_(plan), combine_(combine), seeded_(seeded), prices_(prices), mode_(mode), readings_(readings),
        cycleFacts_(cycleFacts), fewestGates_(fewestGates), targetBounds_(prices, plan),
        seeds_(plan, readings, prices, cycleFacts) {}

  std::expected<void, math::Error> ask(Controls controls = {});
  std::expected<Labels, math::Error> answer(bool fewestGates, InspectRequests inspect = {});

private:
  using RequestOrder = llvm::SmallVector<RequestId, 0>;

  [[nodiscard]] const Stage &stage(RequestId request) const { return plan_.stages[requests_[request].stage]; }
  [[nodiscard]] const Price &price(Answer answer) const {
    return requests_[answer.request].options[answer.label].price;
  }
  std::size_t addOption(RequestId request, Price price, Way way);
  [[nodiscard]] std::optional<Answer> first(RequestId request, std::size_t measure) const;
  void rememberFirst(RequestId request, std::size_t label);
  void prepareZeroes();
  std::expected<Labels, math::Error> openRequests(InspectRequests inspect);
  bool needed(RequestId request);
  std::expected<void, math::Error> activate(RequestId request);
  void connect(RequestId request, llvm::function_ref<RequestId(StageId, Controls)> intern);
  std::expected<void, math::Error> finishRequest(RequestId request, llvm::ArrayRef<Label> fromCycle = {});
  std::expected<void, math::Error> finishWithCycles();
  std::expected<std::size_t, math::Error> priceJoin(RequestId request, llvm::ArrayRef<Answer> operands);
  void addFloor(OptionRequest &request, const Price &floor);
  bool beatenIn(const OptionRequest &request, const Price &floor);
  bool beatenByAskers(RequestId request, const Price &floor);
  void addUse(RequestId operand, UseSource source, bool unchanged, bool active, bool alphaMayVanish);
  void passUses(RequestId request);
  std::expected<void, math::Error> keep(RequestId request, std::size_t label);
  std::expected<void, math::Error> walk(RequestId request);
  std::expected<Labels, math::Error> realize();

  const Plan &plan_;
  Combine &combine_;
  const saturate::Seeded &seeded_;
  TargetPricing &prices_;
  compiler::ExactSelection mode_;
  const SelectionReadings &readings_;
  const CycleFacts *cycleFacts_;
  bool fewestGates_;
  bool eagerCycles_ = false;
  TargetCompletionBounds targetBounds_;
  SelectionSeeds seeds_;
  Controls rootControls_{};
  llvm::SmallVector<bool, 0> mayBeZero_;
  llvm::SmallVector<OptionRequest, 0> requests_;
  RequestOrder finished_;
  llvm::SmallVector<std::size_t, 0> holdings_;
};

void SelectionRun::prepareZeroes() {
  for (const auto [id, stage] : llvm::enumerate(plan_.stages)) {
    if (stage.op == Op::leaf || stage.component) {
      if (stage.component && cycleFacts_ != nullptr) {
        mayBeZero_.push_back(cycleFacts_->mayBeZero[id]);
        continue;
      }
      mayBeZero_.push_back(
          llvm::any_of(stage.offers, [&](const RealizationRef &offer) { return prices_.mayBeZero(*offer); }) ||
          llvm::any_of(stage.operands, [&](StageId operand) { return mayBeZero_[operand]; }));
      continue;
    }
    const auto zeroPart = [&](StageId operand) { return mayBeZero_[operand]; };
    if (stage.op == Op::add) {
      mayBeZero_.push_back(llvm::all_of(stage.operands, zeroPart));
    } else {
      const auto factor = stage.op == Op::scale || stage.op == Op::sum ? prices_.factorAt(stage) : std::nullopt;
      const bool zeroFactor = (stage.op == Op::scale || stage.op == Op::sum) &&
                              (!factor || prices_.exact().is_zero(*factor) != math::Truth::no);
      mayBeZero_.push_back(zeroFactor || llvm::any_of(stage.operands, zeroPart));
    }
  }
}

std::expected<void, math::Error> SelectionRun::ask(Controls rootControls) {
  prepareZeroes();
  rootControls_ = rootControls;
  if (cycleFacts_ == nullptr) {
    return seeds_.prepare();
  }
  if (llvm::none_of(llvm::enumerate(plan_.stages), [&](const auto &entry) {
        const auto [id, stage] = entry;
        return stage.component && cycleFacts_->mayBeZero[id];
      })) {
    return seeds_.prepare();
  }
  eagerCycles_ = true;
  llvm::DenseMap<RequestKey, RequestId> named;
  struct Frame {
    RequestId request;
    bool finish = false;
  };
  llvm::SmallVector<Frame> pending;
  const auto intern = [&](StageId stage, Controls incoming) {
    const auto controls = readings_.observed(stage, incoming);
    const auto [found, inserted] =
        named.try_emplace(RequestKey{stage, controls.extra, controls.branches}, requests_.size());
    if (inserted) {
      requests_.push_back({.stage = stage, .setting = {.controls = controls}});
    }
    if (!requests_[found->second].floor && requests_[found->second].options.empty()) {
      pending.push_back({.request = found->second});
    }
    return found->second;
  };
  (void)intern(plan_.root, rootControls);
  llvm::DenseSet<RequestId> done;
  while (!pending.empty()) {
    const auto [request, finish] = pending.pop_back_val();
    if (done.contains(request)) {
      continue;
    }
    if (finish) {
      done.insert(request);
      finished_.push_back(request);
      continue;
    }
    pending.push_back({.request = request, .finish = true});
    const auto &node = stage(request);
    if (node.component) {
      continue;
    }
    connect(request, intern);
  }
  prices_.work().states += requests_.size();
  return finishWithCycles();
}

void SelectionRun::connect(RequestId request, llvm::function_ref<RequestId(StageId, Controls)> intern) {
  const auto &node = stage(request);
  const auto controls = requests_[request].setting.controls;
  for (const auto [side, operand] : llvm::enumerate(node.operands)) {
    const auto input = intern(operand, controlsOf(node, side, controls));
    requests_[request].inputs.push_back(input);
    if (node.op == Op::add && mayBeZero_[node.operands[1 - side]]) {
      const auto bypass = intern(operand, controls);
      requests_[request].bypass[side] = bypass;
    }
  }
}

std::size_t SelectionRun::addOption(RequestId request, Price price, Way way) {
  auto &options = requests_[request].options;
  const auto label = options.size();
  options.push_back({.price = std::move(price), .ways = {std::move(way)}});
  return label;
}

std::optional<Answer> SelectionRun::first(RequestId request, std::size_t measure) const {
  const auto label = requests_[request].first[measure];
  return label ? std::optional(Answer{.request = request, .label = *label}) : std::nullopt;
}

void SelectionRun::rememberFirst(RequestId request, std::size_t label) {
  auto &current = requests_[request];
  const auto &candidate = current.options[label].price;
  for (const auto [measure, own] : llvm::enumerate(firstMeasures)) {
    auto &first = current.first[measure];
    const auto better = [&](const Price &held) {
      auto order = prices_.comparePrices(candidate, held, own);
      for (const auto other : firstMeasures) {
        if (order != 0) {
          break;
        }
        if (other != own) {
          order = prices_.comparePrices(candidate, held, other);
        }
      }
      return order < 0;
    };
    if (!first || better(current.options[*first].price)) {
      first = label;
    }
  }
}

void SelectionRun::addFloor(OptionRequest &request, const Price &floor) {
  request.floor = request.floor ? prices_.lowerEnvelope(*request.floor, floor) : floor;
}

std::expected<std::size_t, math::Error> SelectionRun::priceJoin(RequestId request, llvm::ArrayRef<Answer> operands) {
  MARBLE_RETURN_IF_ERROR(combine_.exact.context().spend_ops(math::SaturatingCount(1), "pricing exact selection joins"));
  llvm::SmallVector<const Price *, 2> values;
  for (const auto operand : operands) {
    values.push_back(&price(operand));
  }
  Price joined;
  MARBLE_ASSIGN_OR_RETURN(joined, prices_.pricePair(*readings_.joins[requests_[request].stage], values,
                                                    requests_[request].setting.controls));
  return addOption(request, std::move(joined), {.operands = llvm::to_vector<2>(operands)});
}

std::expected<void, math::Error> SelectionRun::finishWithCycles() {
  llvm::SmallVector<CycleEntry> entries;
  for (const auto request : finished_) {
    if (stage(request).component) {
      const auto &state = requests_[request];
      entries.push_back({.stage = state.stage, .controls = state.setting.controls});
    }
  }
  MARBLE_TRY(answers,
             selectCyclic(plan_, combine_, prices_, mode_, fewestGates_, entries, *cycleFacts_, readings_, false));
  std::size_t nextEntry = 0;
  holdings_.resize(requests_.size());
  for (const auto request : finished_) {
    const auto labels =
        stage(request).component ? llvm::ArrayRef<Label>(answers[nextEntry++]) : llvm::ArrayRef<Label>{};
    MARBLE_RETURN_IF_ERROR(finishRequest(request, labels));
    holdings_[request] = requests_[request].options.size();
  }
  return {};
}

std::expected<void, math::Error> SelectionRun::finishRequest(RequestId request, llvm::ArrayRef<Label> fromCycle) {
  auto &current = requests_[request];
  const auto &node = stage(request);
  const auto alias = [&](Answer answer) {
    const auto &value = price(answer);
    addFloor(current, value);
    current.hasZero |= value.zero;
    rememberFirst(request, addOption(request, value, {.operands = {answer}}));
  };
  if (node.op == Op::leaf) {
    const auto add = [&](const Label &label) {
      addFloor(current, label.price);
      current.hasZero |= label.price.zero;
      rememberFirst(request, addOption(request, label.price, {.offer = label.realization}));
    };
    if (node.component) {
      for (const auto &label : fromCycle) {
        add(label);
      }
      return {};
    }
    for (const auto entries : {llvm::ArrayRef(node.offers), llvm::ArrayRef(node.written)}) {
      for (const auto &offer : entries) {
        std::optional<Label> priced;
        MARBLE_ASSIGN_OR_RETURN(priced, prices_.price(offer, current.setting.controls));
        if (priced) {
          add(*priced);
        }
      }
    }
    for (const auto alternative : current.inputs) {
      const auto &child = requests_[alternative];
      if (child.floor) {
        addFloor(current, *child.floor);
        current.hasZero |= child.hasZero;
      }
      for (std::size_t measure = 0; measure < firstMeasures.size(); ++measure) {
        if (const auto chosen = first(alternative, measure)) {
          alias(*chosen);
        }
      }
    }
    return {};
  }
  const auto &left = requests_[current.inputs.front()];
  if (current.inputs.size() == 1) {
    if (left.floor) {
      current.floor = scaleFloor(prices_, node, *left.floor);
      const auto factor = node.op == Op::dsum ? std::nullopt : prices_.factorAt(node);
      current.hasZero = left.hasZero || (factor && prices_.exact().is_zero(*factor) == math::Truth::yes);
    }
  } else {
    const auto &right = requests_[current.inputs.back()];
    if (left.floor && right.floor) {
      current.floor = prices_.joinFloor(*left.floor, *right.floor, node.op, prices_.lowerDataWidth(node));
      current.hasZero = node.op == Op::add ? left.hasZero && right.hasZero : left.hasZero || right.hasZero;
    }
    for (std::size_t side = 0; side < current.bypass.size(); ++side) {
      if (const auto input = current.bypass[side]; input && requests_[current.inputs[1 - side]].hasZero) {
        const auto &bypass = requests_[*input];
        if (bypass.floor) {
          addFloor(current, *bypass.floor);
          current.hasZero |= bypass.hasZero;
        }
        for (std::size_t measure = 0; measure < firstMeasures.size(); ++measure) {
          if (const auto chosen = first(*input, measure)) {
            alias(*chosen);
          }
        }
      }
    }
  }
  llvm::SmallVector<Way, 4> firstPairs;
  for (std::size_t measure = 0; measure < firstMeasures.size(); ++measure) {
    Way way;
    for (const auto input : current.inputs) {
      if (const auto chosen = first(input, measure); chosen && (node.op != Op::add || !price(*chosen).zero)) {
        way.operands.push_back(*chosen);
      }
    }
    if (way.operands.size() == current.inputs.size() && !llvm::is_contained(firstPairs, way)) {
      MARBLE_TRY(label, priceJoin(request, way.operands));
      current.hasZero |= current.options[label].price.zero;
      rememberFirst(request, label);
      firstPairs.push_back(std::move(way));
    }
  }
  return {};
}

bool SelectionRun::beatenIn(const OptionRequest &request, const Price &floor) {
  if (!mayHaveBoundWitness(floor, request.reachesRootUnchanged, fewestGates_, request.substitution)) {
    return false;
  }
  return request.index->findDominator(floor, [&](std::size_t label) {
    const Price &held = request.options[label].price;
    return request.reachesRootUnchanged
               ? prices_.strictlyBeatsBound(held, floor, fewestGates_)
               : prices_.strictlyBeatsPartBound(held, floor, fewestGates_, request.substitution);
  });
}

bool SelectionRun::beatenByAskers(RequestId request, const Price &floor) {
  if (request == 0) {
    return false;
  }
  const auto &initial = requests_[request];
  if (!initial.firstUse) {
    return true;
  }
  const auto beaten = [&](const Use &use) {
    const auto &asker = requests_[use.asker];
    if (!combine_.boundSums) {
      return false;
    }
    return beatenIn(asker, completedFloor(prices_, plan_.stages[use.alternative], use, floor));
  };
  return beaten(*initial.firstUse) && everyCompletedUse(prices_, plan_, requests_, request, beaten, &*initial.firstUse);
}

void SelectionRun::addUse(RequestId operand, UseSource source, bool unchanged, bool active, bool alphaMayVanish) {
  const auto &parent = requests_[source.parent];
  auto &child = requests_[operand];
  child.useSources.push_back(source);
  targetBounds_.addUse(requests_, operand, source);
  ++prices_.work().useSources;
  if (!child.firstUse) {
    if (stage(source.parent).op == Op::leaf) {
      child.firstUse = Use{.asker = source.parent, .alternative = child.stage};
    } else {
      child.firstUse = parent.firstUse;
      completeUse(prices_, plan_, requests_, *child.firstUse, source);
    }
  }
  child.reachesRootUnchanged &= parent.reachesRootUnchanged && unchanged;
  const unsigned slots = active ? (parent.setting.controls.extra == 0 ? 2U : 4U) : 0U;
  child.setting.prepareSlots = std::max(child.setting.prepareSlots, parent.setting.prepareSlots + slots);
  child.setting.alphaMayVanish |= parent.setting.alphaMayVanish || alphaMayVanish;
}

void SelectionRun::passUses(RequestId request) {
  auto &current = requests_[request];
  const Stage &node = stage(request);
  if (node.op == Op::leaf) {
    for (const auto alternative : current.inputs) {
      addUse(alternative, {.parent = request}, true, false, false);
    }
    return;
  }
  if (!current.firstUse) {
    return;
  }
  const bool sum = node.op == Op::add;
  for (const auto [side, input] : llvm::enumerate(current.inputs)) {
    const auto sibling = current.inputs.size() == 2 ? std::optional(current.inputs[1 - side]) : std::nullopt;
    const auto *other = sibling ? &requests_[*sibling] : nullptr;
    const bool mayVanish = (other && !sum) ? mayBeZero_[other->stage]
                                           : (node.op == Op::scale || node.op == Op::sum) && mayBeZero_[current.stage];
    if (!other || other->floor) {
      addUse(input, {.parent = request, .sibling = sibling}, false, sum, mayVanish);
    }
    if (sum && other->hasZero && current.bypass[side]) {
      addUse(*current.bypass[side], {.parent = request, .bypass = true}, true, false, false);
    }
  }
}

std::expected<void, math::Error> SelectionRun::keep(RequestId request, std::size_t label) {
  auto &current = requests_[request];
  const auto read = [&](std::size_t index) -> const Price & { return current.options[index].price; };
  MARBLE_TRY(equal, current.index->offer(label, read));
  if (equal) {
    auto &kept = current.options[*equal];
    if (kept.waysSeen.empty()) {
      kept.waysSeen.insert(kept.ways.front().identity());
    }
    for (const auto &way : current.options[label].ways) {
      ++prices_.work().wayLookups;
      if (kept.waysSeen.insert(way.identity()).second) {
        kept.ways.push_back(way);
      }
    }
  }
  return {};
}

std::expected<void, math::Error> SelectionRun::walk(RequestId request) {
  auto &current = requests_[request];
  const Stage &node = stage(request);
  const auto offer = [&](std::size_t label) -> std::expected<void, math::Error> {
    if (!beatenByAskers(request, current.options[label].price)) {
      return keep(request, label);
    }
    return {};
  };
  const auto alias = [&](Answer answer) { return offer(addOption(request, price(answer), {.operands = {answer}})); };
  if (node.op == Op::leaf) {
    auto inputs = current.inputs;
    varyOrder(inputs, mode_);
    for (const auto input : inputs) {
      for (const auto label : requests_[input].kept) {
        MARBLE_RETURN_IF_ERROR(alias({.request = input, .label = label}));
      }
    }
  } else {
    const RequestId left = current.inputs.front();
    const auto priceWay = [&](llvm::ArrayRef<Answer> operands) -> std::expected<void, math::Error> {
      const auto existing =
          llvm::find_if(llvm::ArrayRef(current.options).take_front(holdings_[request]),
                        [&](const Option &option) { return option.ways.front().operands == operands; });
      if (existing == llvm::ArrayRef(current.options).begin() + holdings_[request]) {
        MARBLE_TRY(label, priceJoin(request, operands));
        return offer(label);
      }
      return {};
    };
    if (current.inputs.size() == 1) {
      for (const auto label : requests_[left].kept) {
        MARBLE_RETURN_IF_ERROR(priceWay({{.request = left, .label = label}}));
      }
    } else {
      const RequestId right = current.inputs.back();
      if (node.op == Op::add) {
        for (std::size_t side = 0; side < current.bypass.size(); ++side) {
          if (const auto input = current.bypass[side]; input && requests_[current.inputs[1 - side]].hasZero) {
            for (const auto label : requests_[*input].kept) {
              MARBLE_RETURN_IF_ERROR(alias({.request = *input, .label = label}));
            }
          }
        }
      }
      prices_.work().pairCapacity += requests_[left].kept.size() * requests_[right].kept.size();
      const auto beaten = [&](const Price &floor) {
        return combine_.boundSums && (beatenIn(current, floor) || beatenByAskers(request, floor));
      };
      const auto pair = [&](std::size_t a, std::size_t b) {
        ++prices_.work().pairOffers;
        return priceWay({{.request = left, .label = a}, {.request = right, .label = b}});
      };
      MARBLE_RETURN_IF_ERROR(visitUncoveredPairs(prices_, requests_[left], requests_[right], node, beaten, pair));
    }
  }
  current.kept = current.index->kept();
  prices_.work().labels += current.kept.size();
  if (const auto &stop = combine_.exact.context().meter_refusal()) {
    return std::unexpected(*stop);
  }
  return {};
}

bool SelectionRun::needed(RequestId request) {
  const auto &current = requests_[request];
  return current.floor && !beatenByAskers(request, *current.floor) &&
         !targetBounds_.beaten(requests_, request, *current.floor);
}

std::expected<void, math::Error> SelectionRun::activate(RequestId request) {
  auto &current = requests_[request];
  current.live = true;
  current.substitution = {.prepareSlack = prices_.prepareSlack(current.setting.prepareSlots),
                          .alphaMayVanish = current.setting.alphaMayVanish};
  current.index =
      std::make_unique<PriceIndex>(prices_, current.reachesRootUnchanged, fewestGates_, current.substitution);
  llvm::SmallVector<std::size_t> held;
  for (const auto [label, option] : llvm::enumerate(current.options)) {
    held.push_back(label);
  }
  varyOrder(held, mode_);
  for (const auto label : held) {
    if (!beatenByAskers(request, current.options[label].price)) {
      MARBLE_RETURN_IF_ERROR(keep(request, label));
    }
  }
  if (request == 0) {
    targetBounds_.recordWitnesses(current);
  }
  return {};
}

std::expected<Labels, math::Error> SelectionRun::openRequests(InspectRequests inspect) {
  requests_.clear();
  finished_.clear();
  holdings_.clear();
  targetBounds_.begin(1, combine_.boundSums, fewestGates_);
  llvm::DenseMap<RequestKey, RequestId> named;
  llvm::SmallVector<RequestOrder, 0> pending(plan_.stages.size());
  const auto intern = [&](StageId stage, Controls incoming) {
    const auto controls = readings_.observed(stage, incoming);
    const auto [found, inserted] =
        named.try_emplace(RequestKey{stage, controls.extra, controls.branches}, requests_.size());
    if (inserted) {
      requests_.push_back({.stage = stage,
                           .setting = {.controls = controls},
                           .floor = seeds_.floor(stage, controls),
                           .hasZero = seeds_.hasZero(stage)});
      pending[stage].push_back(found->second);
      holdings_.push_back(0);
    }
    return found->second;
  };
  (void)intern(plan_.root, rootControls_);
  llvm::SmallVector<CycleEntry> entries;
  RequestOrder cyclicRequests;
  // Every use of an ordinary stage is established before its settings are read.
  for (const auto &requests : llvm::reverse(pending)) {
    for (const auto request : requests) {
      if (!needed(request)) {
        continue;
      }
      const auto &current = requests_[request];
      const auto &node = stage(request);
      if (node.component) {
        entries.push_back({.stage = current.stage, .controls = current.setting.controls});
        cyclicRequests.push_back(request);
        continue;
      }
      // A join supplies no incumbent until its inputs are known. Reuse the
      // representatives at classes, where they can screen whole alternatives.
      if (request == 0 ||
          (node.op == Op::leaf && node.operands.size() + node.offers.size() + node.written.size() > 1)) {
        Labels witnesses;
        MARBLE_ASSIGN_OR_RETURN(witnesses, seeds_.quote(current.stage, current.setting.controls));
        for (auto &label : witnesses) {
          addOption(request, std::move(label.price), {.offer = std::move(label.realization)});
        }
      } else if (node.op == Op::leaf && (!node.offers.empty() || !node.written.empty())) {
        const auto &offer = node.offers.empty() ? node.written.front() : node.offers.front();
        std::optional<Label> priced;
        MARBLE_ASSIGN_OR_RETURN(priced, prices_.price(offer, current.setting.controls));
        if (priced) {
          addOption(request, std::move(priced->price), {.offer = std::move(priced->realization)});
        }
      }
      holdings_[request] = current.options.size();
      MARBLE_RETURN_IF_ERROR(activate(request));
      connect(request, intern);
      passUses(request);
      finished_.push_back(request);
    }
  }
  prices_.work().states += requests_.size();
  std::ranges::reverse(finished_);
  if (!entries.empty()) {
    llvm::SmallVector<Labels, 0> answers;
    MARBLE_ASSIGN_OR_RETURN(
        answers, selectCyclic(plan_, combine_, prices_, mode_, fewestGates_, entries, *cycleFacts_, readings_, false));
    for (const auto [request, labels] : llvm::zip_equal(cyclicRequests, answers)) {
      for (auto &label : labels) {
        addOption(request, std::move(label.price), {.offer = std::move(label.realization)});
      }
      MARBLE_RETURN_IF_ERROR(activate(request));
      requests_[request].kept = requests_[request].index->kept();
      prices_.work().labels += requests_[request].kept.size();
    }
  }
  if (inspect) {
    inspect(requests_, finished_);
  }
  for (const auto request : finished_) {
    MARBLE_RETURN_IF_ERROR(
        combine_.exact.context().spend_ops(math::SaturatingCount(1), "visiting exact selection states"));
    MARBLE_RETURN_IF_ERROR(walk(request));
  }
  return realize();
}

std::expected<Labels, math::Error> SelectionRun::answer(bool fewestGates, InspectRequests inspect) {
  fewestGates_ = fewestGates;
  if (!eagerCycles_) {
    return openRequests(inspect);
  }
  targetBounds_.begin(requests_.size(), combine_.boundSums, fewestGates);
  for (const auto [id, request] : llvm::enumerate(requests_)) {
    request.options.resize(holdings_[id]);
    for (auto &option : request.options) {
      option.ways.resize(1);
      option.waysSeen.clear();
    }
    request.setting = {.controls = request.setting.controls};
    request.index.reset();
    request.operandBoxes = {};
    request.useSources.clear();
    request.firstUse.reset();
    request.kept.clear();
    request.live = false;
    request.reachesRootUnchanged = true;
  }
  for (const auto request : llvm::reverse(finished_)) {
    if (!needed(request)) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(activate(request));
    passUses(request);
  }
  if (inspect) {
    inspect(requests_, finished_);
  }
  for (const auto request : finished_) {
    if (requests_[request].live) {
      MARBLE_RETURN_IF_ERROR(
          combine_.exact.context().spend_ops(math::SaturatingCount(1), "visiting exact selection states"));
      MARBLE_RETURN_IF_ERROR(walk(request));
    }
  }
  return realize();
}

std::expected<Labels, math::Error> SelectionRun::realize() {
  llvm::DenseMap<std::pair<RequestId, std::size_t>, RealizationRef> realized;
  struct Frame {
    Answer answer;
    bool finish = false;
  };
  const auto key = [](Answer answer) { return std::pair(answer.request, answer.label); };
  Labels result;
  for (const auto root : requests_.front().kept) {
    llvm::SmallVector<Frame> pending{{.answer = {.request = 0, .label = root}}};
    while (!pending.empty()) {
      const auto [answer, finish] = pending.pop_back_val();
      if (realized.contains(key(answer))) {
        continue;
      }
      const auto &ways = requests_[answer.request].options[answer.label].ways;
      if (!finish) {
        pending.push_back({.answer = answer, .finish = true});
        for (const Way &way : ways) {
          for (const Answer operand : way.operands) {
            if (!realized.contains(key(operand))) {
              pending.push_back({.answer = operand});
            }
          }
        }
        continue;
      }
      RealizationRef least;
      const auto &node = stage(answer.request);
      for (const Way &way : ways) {
        RealizationRef candidate = way.offer;
        if (!candidate) {
          llvm::SmallVector<RealizationRef, 2> operands;
          for (const Answer operand : way.operands) {
            operands.push_back(realized.lookup(key(operand)));
          }
          if (node.op == Op::leaf || (node.op == Op::add && operands.size() == 1)) {
            candidate = operands.front();
          } else {
            const auto made = assemble(combine_, seeded_, node, operands);
            if (mlir::failed(made)) {
              if (const auto &stop = combine_.exact.context().meter_refusal()) {
                return std::unexpected(*stop);
              }
              return math::internal_error("An exact selection label could not be assembled");
            }
            candidate = *made;
          }
        }
        if (!least || prices_.content().compare(*candidate, *least) < 0) {
          least = std::move(candidate);
        }
      }
      realized.try_emplace(key(answer), std::move(least));
    }
    const auto &chosen = realized.lookup(std::pair(RequestId{0}, root));
    std::optional<Label> walked;
    MARBLE_ASSIGN_OR_RETURN(walked, prices_.price(chosen, requests_.front().setting.controls));
    if (!walked) {
      return math::internal_error("An exact selection label could not be priced");
    }
    if (!prices_.samePrice(walked->price, requests_.front().options[root].price)) {
      return math::internal_error("An exact selection label differs from its whole-realization price");
    }
    result.push_back(*std::move(walked));
  }
  return result;
}

} // namespace

std::expected<Labels, math::Error> select(const Plan &plan, Combine &combine, const saturate::Seeded &seeded,
                                          TargetPricing &prices, compiler::ExactSelection mode, bool fewestGates) {
  return selectWithControls(plan, combine, seeded, prices, mode, fewestGates, {});
}

static std::expected<Labels, math::Error> selectUsingFacts(const Plan &plan, Combine &combine,
                                                           const saturate::Seeded &seeded, TargetPricing &prices,
                                                           compiler::ExactSelection mode, bool fewestGates,
                                                           Controls controls, const SelectionReadings &readings,
                                                           const CycleFacts *facts, InspectRequests inspect = {}) {
  if (plan.stages[plan.root].component && facts != nullptr) {
    const CycleEntry entry{.stage = plan.root, .controls = controls};
    auto answers = selectCyclic(plan, combine, prices, mode, fewestGates, {entry}, *facts, readings, true);
    if (!answers) {
      return std::unexpected(std::move(answers).error());
    }
    return std::move(answers->front());
  }
  SelectionRun run(plan, combine, seeded, prices, mode, readings, facts, fewestGates);
  MARBLE_RETURN_IF_ERROR(run.ask(controls));
  return run.answer(fewestGates, inspect);
}

std::expected<Labels, math::Error> selectWithControls(const Plan &original, Combine &combine,
                                                      const saturate::Seeded &seeded, TargetPricing &prices,
                                                      compiler::ExactSelection mode, bool fewestGates,
                                                      Controls controls, InspectRequests inspect) {
  const auto bypassed = withoutProvedZeroSummands(original, prices);
  const auto &plan = bypassed ? *bypassed : original;
  MARBLE_TRY(readings, readSelection(plan, combine, seeded));
  if (plan.componentStepLimits.empty()) {
    return selectUsingFacts(plan, combine, seeded, prices, mode, fewestGates, controls, readings, nullptr, inspect);
  }
  MARBLE_TRY(facts, analyzeCycles(prices, plan));
  return selectUsingFacts(plan, combine, seeded, prices, mode, fewestGates, controls, readings, &facts, inspect);
}

std::expected<void, math::Error> selectAndPublish(const Plan &original, Combine &combine,
                                                  const saturate::Seeded &seeded, TargetPricing &prices,
                                                  compiler::ExactSelection mode, compiler::ExactSelectionTarget &out) {
  const auto bypassed = withoutProvedZeroSummands(original, prices);
  const auto &plan = bypassed ? *bypassed : original;
  MARBLE_TRY(readings, readSelection(plan, combine, seeded));
  if (!plan.componentStepLimits.empty()) {
    MARBLE_TRY(facts, analyzeCycles(prices, plan));
    MARBLE_TRY(frontier, selectUsingFacts(plan, combine, seeded, prices, mode, false, {}, readings, &facts));
    MARBLE_TRY(gates, selectUsingFacts(plan, combine, seeded, prices, mode, true, {}, readings, &facts));
    return prices.publish(frontier, gates, out);
  }
  SelectionRun run(plan, combine, seeded, prices, mode, readings);
  MARBLE_RETURN_IF_ERROR(run.ask());
  MARBLE_TRY(frontier, run.answer(false));
  MARBLE_TRY(gates, run.answer(true));
  return prices.publish(frontier, gates, out);
}

} // namespace marble::select::exact_selection

namespace marble::select {

mlir::LogicalResult Selector::runExact(compiler::ExactSelection mode, llvm::ArrayRef<math::Names> resolved,
                                       std::vector<compiler::ExactSelectionTarget> &out,
                                       llvm::ArrayRef<std::optional<math::XId>> certifiedLowerBounds) {
  const auto &context = combine_.exact.context();
  MARBLE_CHECK(plan, exact_selection::buildPlan(*this, seeded_));
  out.resize(targets_.size());
  for (const std::size_t target : targetOrder()) {
    auto &result = out[target];
    const auto before = context.work_spent();
    std::expected<void, math::Error> outcome;
    std::optional<math::Error> cut;
    MARBLE_CHECK_OK(atSize(
        target,
        [&] {
          const auto lower = certifiedLowerBounds.empty() ? std::nullopt : certifiedLowerBounds[target];
          exact_selection::TargetPricing prices(*this, combine_, seeded_, target, resolved[target], result.work, lower);
          if (mode == compiler::ExactSelection::everyCandidateConsidered) {
            outcome = exact_selection::enumerateAndPublish(*this, combine_, seeded_, prices, result);
          } else {
            outcome = exact_selection::selectAndPublish(*plan, combine_, seeded_, prices, mode, result);
          }
          return mlir::success();
        },
        &cut));
    result.work.steps = context.work_spent() - before;
    if (const auto &fault = combine_.exact.host_fault()) {
      return reportInternalError(seeded_.terms->here(), "pricing exact selection", *fault, model().name(), targets_);
    }
    if (!cut && !outcome) {
      cut = outcome.error();
    }
    if (cut && math::implementation_fault(cut->code)) {
      return reportInternalError(seeded_.terms->here(), "checking exact selection", *cut, model().name(), targets_);
    }
    if (cut) {
      result.frontier.clear();
      result.headlines.clear();
      result.alphaInterval.reset();
      result.stopped = cut->message;
      const std::string advice = cut->remedy().advice();
      if (!advice.empty() && !result.stopped->contains(advice)) {
        *result.stopped += " " + advice;
      }
    }
  }
  return mlir::success();
}

} // namespace marble::select
