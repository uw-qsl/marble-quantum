#include "ExactSelection.h"

#include "Compile/Frontier.h"
#include "marble/Circuit/Count.h"
#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace marble::select::exact_selection {
namespace {

std::partial_ordering order(math::Truth less, math::Truth greater) {
  if (less == math::Truth::yes) {
    return std::partial_ordering::less;
  }
  if (greater == math::Truth::yes) {
    return std::partial_ordering::greater;
  }
  return less == math::Truth::no && greater == math::Truth::no ? std::partial_ordering::equivalent
                                                               : std::partial_ordering::unordered;
}

// An asker reads α separately from the counts composing its judged values. In particular, the cost part of α·cost
// needs the preparation margin when α changes, and the three parts of qubits compose independently.
constexpr std::array partCounts{
    std::pair{Coordinate::alphaTimesCost, &Price::cost},
    std::pair{Coordinate::qubits, &Price::width},
    std::pair{Coordinate::qubits, &Price::ancillas},
    std::pair{Coordinate::qubits, &Price::peak},
};

template <bool includeCost> bool countsAreNoGreater(TargetPricing &pricing, const Price &left, const Price &right) {
  return everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.role == RungRole::judged && (includeCost || rung.coordinate != Coordinate::alphaTimesCost)) {
      return llvm::all_of(partCounts, [&](const auto &part) {
        const auto [coordinate, count] = part;
        return coordinate != rung.coordinate || pricing.compare(left.*count, right.*count) <= 0;
      });
    }
    return true;
  });
}

} // namespace

math::XId TargetPricing::scaledCost(const Price &price) {
  if (price.alphaCost == math::XId{}) {
    math::OpenIntegers arithmetic(exact());
    price.alphaCost = exact().mul_open(price.alpha, arithmetic.expression(price.cost));
  }
  return price.alphaCost;
}

std::optional<Enclosure> TargetPricing::boundsOf(math::XId value) {
  const auto [observed, inserted] = alphaReadings_.try_emplace(value.value);
  if (inserted) {
    kept(kKeptWords<decltype(alphaReadings_)::value_type>);
    observed->second.bounds = enclosureOf(exact(), value);
  }
  return observed->second.bounds;
}

std::optional<math::Truth> TargetPricing::offerZero(const Realization &source) {
  if (selector_.missingPriceAt(source, target_)) {
    return std::nullopt;
  }
  const auto alpha = selector_.alphaAt(source, target_);
  return alpha && !exact().reads_found(*alpha) ? exact().is_zero(*alpha) : math::Truth::unknown;
}

bool TargetPricing::mayBeZero(const Realization &source) {
  return offerZero(source).value_or(math::Truth::no) != math::Truth::no;
}

std::expected<std::optional<Price>, math::Error> TargetPricing::floorAcrossControls(const Realization &offer) {
  if (selector_.missingPriceAt(offer, target_)) {
    return std::nullopt;
  }
  const auto alpha = resolvedAlpha(offer);
  Registers registers;
  MARBLE_ASSIGN_OR_RETURN(registers, selector_.registersAt(offer, target_));
  const auto zero = alpha ? exact().is_zero(*alpha) : math::Truth::unknown;
  Price floor{.alpha = alpha.value_or(exact().number(math::Rational(0))),
              .width = std::move(registers.width),
              .ancillas = std::move(registers.ancillas),
              .efficient = offer.efficient,
              .zero = zero == math::Truth::yes,
              .positive = zero == math::Truth::no,
              .alphaIsOpen = !alpha};
  math::OpenIntegers counts(exact());
  floor.qubits = counts.sum(floor.width, floor.ancillas);
  if (!offer.leaf) {
    return floor;
  }
  // Groups present in every form use their least control setting.
  // Each conditional group is absent in at least one setting.
  Inventory always;
  for (const auto &group : offer.leaf->inventory.groups) {
    if (group.occurs == GatePresence::always && !group.whereControlled) {
      always.groups.push_back(group);
    }
  }
  const auto &names = selector_.targets()[target_];
  Tally tally;
  MARBLE_ASSIGN_OR_RETURN(
      tally, select::tallyAt(exact(), always, 0, 0, names, floorCounts_, combine_.model.countsCliffords()));
  const auto gates = countsOf(counts, tally, Registers{});
  floor.qubits = counts.sum(floor.qubits, tally.peak);
  if (counts.failure()) {
    return std::unexpected(*counts.failure());
  }
  if (gates.t.written() && gates.r.written() && gates.cliffords.written()) {
    floor.cost = combine_.model.cost(*gates.t.written(), *gates.r.written(), *gates.cliffords.written());
  }
  floor.gates = gates.gates;
  floor.peak = std::move(tally.peak);
  return floor;
}

std::optional<math::XId> TargetPricing::factorAt(const Stage &stage) {
  const auto [entry, inserted] = factors_.try_emplace(stage.term.value);
  if (inserted) {
    kept(kKeptWords<decltype(factors_)::value_type>);
    const auto &term = seeded_.terms->at(stage.term);
    const auto factor = stage.op == Op::scale ? mlir::FailureOr<math::XId>(exact().abs(exact().scalar(term.formula)))
                                              : valuesOf(exact(), combine_.queries, term.shape);
    if (mlir::succeeded(factor)) {
      const auto value = exact().at(*factor, selector_.targets()[target_], math::Powers::open);
      if (value) {
        entry->second = *value;
      }
    }
  }
  return entry->second;
}

math::OpenInteger TargetPricing::lowerDataWidth(const Stage &stage) {
  if (stage.op != Op::matmul && stage.op != Op::kron && stage.op != Op::add) {
    return {};
  }
  const auto at = [&](ShapeType shape) {
    const auto [entry, inserted] = dataWidths_.try_emplace(shape);
    if (inserted) {
      kept(kKeptWords<decltype(dataWidths_)::value_type>);
      const auto width = combine_.widthOf(shape);
      if (mlir::succeeded(width)) {
        const auto value = exact().at(*width, selector_.targets()[target_], math::Powers::open);
        if (value) {
          math::OpenIntegers counts(exact());
          const auto result = counts.of(*value);
          if (!counts.failure()) {
            entry->second = result;
          }
        }
      }
    }
    return entry->second;
  };
  const auto input = at(stage.type.getCols());
  // A sum with an empty input register can still require branch preparation for its output.
  return stage.op == Op::add && !provesNonemptyDataRegister(input) ? at(stage.type.getRows()) : input;
}

math::OpenInteger TargetPricing::prepareSlack(std::uint64_t rotations) const {
  if (rotations == 0) {
    return {};
  }
  const CostModel &model = selector_.model();
  const math::Integer perRotation =
      std::max({model.cost(1, 0, circuit::rotationCliffords<std::int64_t>(1)), model.cost(0, 1, 0),
                model.cost(0, 0, circuit::rotationCliffords<std::int64_t>(0))});
  return math::Integer::from_natural(rotations) * perRotation;
}

std::expected<std::optional<Label>, math::Error> TargetPricing::price(RealizationRef realization, Controls context) {
  if (selector_.missingPriceAt(*realization, target_)) {
    return std::nullopt;
  }
  const auto reading = OfferReading{realization->serial.value, context.extra, context.branches};
  if (const auto known = offerPrices_.find(reading); known != offerPrices_.end()) {
    return Label{.realization = std::move(realization), .price = known->second};
  }
  ++work_.prices;
  MARBLE_TRY(unresolvedAlpha, selector_.alphaAt(*realization, target_));
  const math::XId alpha = valuation_.resolve(exact(), unresolvedAlpha);
  TallyValuation *valuation = valuation_.names.found.empty() ? nullptr : &valuation_;
  if (valuation != nullptr) {
    valuation_.roots.try_emplace(realization.get(), realization);
  }
  const auto before = valuation_.compositions;
  MARBLE_TRY(tally, selector_.tallyAt(*realization, target_, context.extra, context.branches, valuation));
  work_.resolvedTallies += valuation_.compositions - before;
  MARBLE_TRY(registers, selector_.registersAt(*realization, target_));
  const bool efficient = realization->efficient;
  MARBLE_TRY(claim, realization->countClaim.at(exact(), selector_.targets()[target_]));
  MARBLE_TRY(price,
             finishPrice({.alpha = alpha, .tally = &tally, .registers = &registers}, alpha, efficient, isExact(claim)));
  if (offerPrices_.try_emplace(reading, price).second) {
    kept(kKeptWords<decltype(offerPrices_)::value_type>);
  }
  return Label{.realization = std::move(realization), .price = price};
}

std::expected<Price, math::Error> TargetPricing::pricePair(const Realization &join,
                                                           llvm::ArrayRef<const Price *> operands, Controls context) {
  const auto reading = JoinReading{join.serial.value, context.extra, context.branches, operands.front()->reading,
                                   operands.back()->reading};
  const bool shareable = operands.front()->reading != 0 && operands.back()->reading != 0;
  if (shareable) {
    if (const auto known = joinPrices_.find(reading); known != joinPrices_.end()) {
      return known->second;
    }
  }
  ++work_.prices;
  llvm::SmallVector<math::XId, 2> alphas;
  llvm::SmallVector<Tally, 2> tallies;
  llvm::SmallVector<Registers, 2> registers;
  bool efficient = true;
  bool exactClaim = !join.countClaim.boundAtEverySize();
  for (const Price *operand : operands) {
    alphas.push_back(operand->alpha);
    // A join adds these counts. The operand's T and Cliffords already include its ANDs.
    tallies.push_back({.peak = operand->peak,
                       .t = operand->t,
                       .r = operand->r,
                       .gates = operand->gates,
                       .cliffords = operand->cliffords});
    // These are all the operand's held ancillas, including its conditional allocations.
    registers.push_back({.width = operand->width, .ancillas = operand->ancillas});
    efficient &= operand->efficient;
    exactClaim &= operand->countsAreExact;
  }
  PriceReadings readings;
  MARBLE_TRY(composed, selector_.composePrice(join, target_, context.extra, context.branches,
                                              {.alphas = llvm::ArrayRef(alphas),
                                               .tallies = llvm::ArrayRef(tallies),
                                               .registers = llvm::ArrayRef(registers),
                                               .joinMemo = &joinMemo_},
                                              &readings));
  Price price;
  MARBLE_ASSIGN_OR_RETURN(price, finishPrice(composed, composed.alpha, efficient, exactClaim));
  if (shareable && joinPrices_.try_emplace(reading, price).second) {
    kept(kKeptWords<decltype(joinPrices_)::value_type>);
  }
  return price;
}

std::expected<Price, math::Error> TargetPricing::finishPrice(ComposedPrice composed, math::XId alpha, bool efficient,
                                                             bool exactClaim) {
  auto &x = exact();
  const Tally &tally = *composed.tally;
  const Registers &registers = *composed.registers;
  math::OpenIntegers arithmetic(x);
  GateCounts counts = countsOf(arithmetic, tally, registers);
  if (!combine_.model.countsCliffords()) {
    counts.cliffords = math::OpenInteger{};
  }
  math::OpenInteger cost;
  if (counts.t.written() != nullptr && counts.r.written() != nullptr && counts.cliffords.written() != nullptr) {
    cost = combine_.model.cost(*counts.t.written(), *counts.r.written(), *counts.cliffords.written());
  } else {
    const auto cliffords =
        combine_.model.countsCliffords() ? std::optional(arithmetic.expression(counts.cliffords)) : std::nullopt;
    MARBLE_TRY(value,
               combine_.model.cost(x, arithmetic.expression(counts.t), arithmetic.expression(counts.r), cliffords));
    cost = arithmetic.of(value);
  }
  const bool alphaIsOpen = x.reads_found(alpha);
  const auto bounds = alphaIsOpen ? std::nullopt : boundsOf(alpha);
  auto zero = math::Truth::unknown;
  if (!alphaIsOpen) {
    auto &known = alphaReadings_.find(alpha.value)->second.zero;
    zero = known ? *known : x.is_zero(alpha);
    if (zero != math::Truth::unknown) {
      known = zero;
    }
  }
  if (arithmetic.failure()) {
    return std::unexpected(*arithmetic.failure());
  }
  return Price{.alpha = alpha,
               .alphaBounds = bounds,
               .cost = std::move(cost),
               .t = std::move(counts.t),
               .r = std::move(counts.r),
               .cliffords = std::move(counts.cliffords),
               .gates = std::move(counts.gates),
               .width = registers.width,
               .ancillas = std::move(counts.ancillas),
               .peak = tally.peak,
               .qubits = std::move(counts.qubits),
               .efficient = efficient,
               .countsAreExact = exactClaim && tally.exactRotations,
               .zero = zero == math::Truth::yes,
               .positive = zero == math::Truth::no,
               .alphaIsOpen = alphaIsOpen,
               .reading = work_.prices};
}

bool TargetPricing::samePrice(const Price &left, const Price &right) {
  if (left.efficient != right.efficient || left.countsAreExact != right.countsAreExact || left.zero != right.zero ||
      left.positive != right.positive || left.alphaIsOpen != right.alphaIsOpen ||
      compare(left.alpha, right.alpha) != 0) {
    return false;
  }
  for (const auto coordinate : {&Price::cost, &Price::t, &Price::r, &Price::cliffords, &Price::gates, &Price::width,
                                &Price::ancillas, &Price::peak, &Price::qubits}) {
    if (compare(left.*coordinate, right.*coordinate) != 0) {
      return false;
    }
  }
  return true;
}

std::partial_ordering TargetPricing::compare(math::XId left, math::XId right) {
  if (left == right) {
    return std::partial_ordering::equivalent;
  }
  // These are the same certified enclosures the index reads, their ends exact. An overlap still goes to the exact
  // decider.
  const auto a = alphaReadings_.find(left.value);
  const auto b = alphaReadings_.find(right.value);
  if (a != alphaReadings_.end() && b != alphaReadings_.end() && a->second.bounds && b->second.bounds) {
    if (a->second.bounds->second < b->second.bounds->first) {
      return std::partial_ordering::less;
    }
    if (b->second.bounds->second < a->second.bounds->first) {
      return std::partial_ordering::greater;
    }
  }
  const math::Truth less = exact().less(left, right);
  if (less == math::Truth::yes) {
    return std::partial_ordering::less;
  }
  return order(less, exact().less(right, left));
}

std::partial_ordering TargetPricing::compare(const math::OpenInteger &left, const math::OpenInteger &right) {
  if (left == right) {
    return std::partial_ordering::equivalent;
  }
  if (left.written() != nullptr && right.written() != nullptr) {
    return *left.written() <=> *right.written();
  }
  math::OpenIntegers arithmetic(exact());
  const math::Truth less = arithmetic.less(left, right);
  if (less == math::Truth::yes) {
    return std::partial_ordering::less;
  }
  return order(less, arithmetic.less(right, left));
}

std::partial_ordering TargetPricing::compareAtRoot(const Label &left, const Label &right, Coordinate coordinate) {
  if (coordinate == Coordinate::content) {
    return content_.compare(*left.realization, *right.realization);
  }
  return comparePrices(left.price, right.price, coordinate);
}

std::partial_ordering TargetPricing::comparePrices(const Price &a, const Price &b, Coordinate coordinate) {
  switch (coordinate) {
  case Coordinate::efficiency:
    return a.efficient <=> b.efficient;
  case Coordinate::exactCounts:
    return a.countsAreExact <=> b.countsAreExact;
  case Coordinate::alpha:
    return a.alphaIsOpen || b.alphaIsOpen ? std::partial_ordering::unordered : compare(a.alpha, b.alpha);
  case Coordinate::alphaTimesCost:
    return a.alphaIsOpen || b.alphaIsOpen ? std::partial_ordering::unordered : compare(scaledCost(a), scaledCost(b));
  case Coordinate::qubits:
    return compare(a.qubits, b.qubits);
  case Coordinate::tGates:
    return compare(a.t, b.t);
  case Coordinate::cliffords:
    return compare(a.cliffords, b.cliffords);
  case Coordinate::gates:
    return compare(a.gates, b.gates);
  case Coordinate::content:
  case Coordinate::headlineMeasure:
    break;
  }
  return std::partial_ordering::unordered;
}

bool TargetPricing::covers(const Label &left, const Label &right, bool atRoot, bool fewestGates,
                           const Substitution &substitution) {
  if (atRoot) {
    return coversSelectionPoint(fewestGates, false,
                                [&](Coordinate coordinate) { return compareAtRoot(left, right, coordinate); });
  }
  return covers(left.price, right.price, false, fewestGates, substitution);
}

bool TargetPricing::covers(const Price &a, const Price &b, bool atRoot, bool fewestGates,
                           const Substitution &substitution) {
  if (atRoot) {
    return coversSelectionPoint(fewestGates, false, [&](Coordinate coordinate) {
      return coordinate == Coordinate::content ? std::partial_ordering::equivalent : comparePrices(a, b, coordinate);
    });
  }
  if ((b.efficient && !a.efficient) || a.zero != b.zero || a.alphaIsOpen != b.alphaIsOpen ||
      (a.alphaIsOpen && a.alpha != b.alpha)) {
    return false;
  }
  const auto alpha = compare(a.alpha, b.alpha);
  if (substitution.readsAlpha && alpha != 0) {
    return false;
  }
  const auto gates = compare(a.gates, b.gates);
  if (fewestGates && gates != 0) {
    // The ordinary combinators add written gates, irrespective of their angle classes.
    return gates < 0;
  }
  if (substitution.requiresMatchingAlpha(false) && alpha != 0) {
    return false;
  }
  if (!countsAreNoGreater<true>(*this, a, b)) {
    return false;
  }
  if (!(alpha <= 0)) {
    return false;
  }
  math::OpenIntegers counts(exact());
  const auto cost = compare(alpha < 0 ? counts.sum(a.cost, substitution.prepareSlack) : a.cost, b.cost);
  if (!(cost <= 0) || counts.failure()) {
    return false;
  }
  const bool alphaStays = !substitution.alphaMayVanish && !a.alphaIsOpen;
  if (alphaStays && (alpha < 0 || (cost < 0 && a.positive && b.positive))) {
    return true;
  }
  if ((b.countsAreExact && !a.countsAreExact) || (alpha != 0 && !substitution.prepareSlack.is_zero())) {
    return false; // Equal completion costs can then hide different T and Clifford counts.
  }
  // Ancilla and workspace advantages can disappear in the parent, as can the exact-count mark.
  // Each of these tie coordinates must still prefer the replacement when the judged coordinates become equal.
  auto tie = std::partial_ordering::equivalent;
  everySelectionRung([&]<SelectionRung rung>() {
    if constexpr (rung.role == RungRole::tie && rung.coordinate != Coordinate::exactCounts &&
                  rung.coordinate != Coordinate::content) {
      tie = rung.coordinate == Coordinate::gates ? gates : comparePrices(a, b, rung.coordinate);
    }
    return tie == 0;
  });
  return tie <= 0;
}

bool TargetPricing::strictlyBeatsBound(const Price &left, const Price &floor, bool fewestGates) {
  if (left.alphaIsOpen || !mayHaveBoundWitness(floor, true, fewestGates, {})) {
    return false;
  }
  return coversSelectionPoint(fewestGates, true,
                              [&](Coordinate coordinate) { return comparePrices(left, floor, coordinate); });
}

bool TargetPricing::strictlyBeatsPartBound(const Price &left, const Price &floor, bool fewestGates,
                                           const Substitution &substitution) {
  if (!mayHaveBoundWitness(floor, false, fewestGates, substitution) || !left.positive ||
      (floor.efficient && !left.efficient)) {
    return false;
  }
  if (fewestGates) {
    if (const auto gateOrder = compare(left.gates, floor.gates); gateOrder != 0) {
      return gateOrder < 0;
    }
  }
  if (substitution.alphaMayVanish || !countsAreNoGreater<false>(*this, left, floor)) {
    return false;
  }
  const auto alpha = compare(left.alpha, floor.alpha);
  if (!(alpha <= 0) || !(compare(left.cost, floor.cost) <= 0)) {
    return false;
  }
  math::OpenIntegers counts(exact());
  // The floor can understate the alpha, even where it equals the witness's alpha.
  const auto cost = compare(counts.sum(left.cost, substitution.prepareSlack), floor.cost);
  return !counts.failure() && cost <= 0 && (cost < 0 || alpha < 0);
}

void TargetPricing::addPreparationFloor(Price &floor, const math::OpenInteger &dataWidth, unsigned extra) {
  if (extra == 0 || !provesNonemptyDataRegister(dataWidth)) {
    return;
  }
  // The two branch rotations both use the ladder of external controls,
  // irrespective of how their own angles are classified.
  math::OpenIntegers counts(exact());
  const auto ladder = math::Integer::from_natural(extra - 1);
  const auto t = ladder * math::Integer::from_natural(2 * circuit::kAndT);
  const auto cliffords = ladder * math::Integer::from_natural(2 * (circuit::kAndCliffords + circuit::kUnandCliffords)) +
                         math::Integer::from_natural(2 * circuit::kControlledRotationCliffords);
  floor.cost = counts.sum(floor.cost, combine_.model.cost(t, math::Integer(0), cliffords));
  floor.alphaCost = {};
  const auto peak = counts.larger(floor.peak, ladder);
  floor.qubits = counts.sum(counts.sum(floor.width, floor.ancillas), peak);
  floor.peak = peak;
  floor.alphaIsOpen |= counts.failure().has_value();
}

Price TargetPricing::joinFloor(const Price &left, const Price &right, Op op, const math::OpenInteger &dataWidth) {
  auto &x = exact();
  math::OpenIntegers arithmetic(x);
  const bool sum = op == Op::add;
  const auto alpha = sum ? x.add(left.alpha, right.alpha) : x.mul_open(left.alpha, right.alpha);
  const auto cost = arithmetic.sum(left.cost, right.cost);
  auto ancillas = arithmetic.sum(left.ancillas, right.ancillas);
  auto gates = arithmetic.sum(left.gates, right.gates);
  if (sum) {
    // The branch qubit is allocated even where scalar identity operands need no rotations.
    // Zero-alpha bypasses are considered separately.
    ancillas = arithmetic.sum(ancillas, math::Integer(1));
    if (provesNonemptyDataRegister(dataWidth)) {
      gates = arithmetic.sum(gates, math::Integer(2));
    }
  }
  const auto peak = arithmetic.larger(left.peak, right.peak);
  // A tensor keeps both widths (some of them as ancillas). A product keeps at least the right width.
  const auto width = sum              ? arithmetic.larger(left.width, right.width)
                     : op == Op::kron ? arithmetic.sum(left.width, right.width)
                                      : right.width;
  const auto qubits = arithmetic.sum(arithmetic.sum(arithmetic.larger(width, dataWidth), ancillas), peak);
  return {.alpha = alpha,
          .alphaBounds = boundsOf(alpha),
          .cost = cost,
          .t = arithmetic.sum(left.t, right.t),
          .r = arithmetic.sum(left.r, right.r),
          .cliffords = arithmetic.sum(left.cliffords, right.cliffords),
          .gates = gates,
          .width = sum ? width : dataWidth,
          .ancillas = ancillas,
          .peak = peak,
          .qubits = qubits,
          .efficient = left.efficient && right.efficient,
          .positive = sum ? left.positive || right.positive : left.positive && right.positive,
          .alphaIsOpen = left.alphaIsOpen || right.alphaIsOpen || arithmetic.failure().has_value()};
}

Price TargetPricing::lowerEnvelope(const Price &left, const Price &right) {
  auto &x = exact();
  const auto smaller = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
    if (const auto order = compare(a, b); order <= 0) {
      return a;
    } else if (order > 0) {
      return b;
    }
    return math::OpenInteger{}; // all price coordinates are nonnegative
  };
  const auto lowerValue = [&](math::XId a, math::XId b) {
    if (const auto order = compare(a, b); order <= 0) {
      return a;
    } else if (order > 0) {
      return b;
    }
    return x.number(math::Rational(0));
  };
  return {.alpha = lowerValue(left.alpha, right.alpha),
          .alphaBounds = std::nullopt,
          .cost = smaller(left.cost, right.cost),
          .t = smaller(left.t, right.t),
          .r = smaller(left.r, right.r),
          .cliffords = smaller(left.cliffords, right.cliffords),
          .gates = smaller(left.gates, right.gates),
          .width = smaller(left.width, right.width),
          .ancillas = smaller(left.ancillas, right.ancillas),
          .peak = smaller(left.peak, right.peak),
          .qubits = smaller(left.qubits, right.qubits),
          .efficient = left.efficient || right.efficient,
          .zero = left.zero || right.zero,
          .positive = left.positive && right.positive,
          .alphaIsOpen = left.alphaIsOpen || right.alphaIsOpen};
}

compiler::ExactSelectionPoint TargetPricing::point(const Label &label) {
  const Price &p = label.price;
  math::OpenIntegers arithmetic(exact());
  return {.realization = compile::describe(*label.realization, exact()),
          .alpha = p.alphaIsOpen ? std::string(compiler::kUnknown) : exact().text(p.alpha),
          .alphaCost = p.alphaIsOpen ? std::string(compiler::kUnknown) : exact().text(scaledCost(p)),
          .t = arithmetic.text(p.t),
          .r = arithmetic.text(p.r),
          .qubits = arithmetic.text(p.qubits),
          .gates = arithmetic.text(p.gates),
          .cliffords = arithmetic.text(p.cliffords),
          .efficient = p.efficient,
          .countsAreExact = p.countsAreExact};
}

std::expected<void, math::Error> TargetPricing::publish(llvm::ArrayRef<Label> frontier, llvm::ArrayRef<Label> gates,
                                                        compiler::ExactSelectionTarget &out) {
  const auto ordered = [&](HeadlineMeasure measure, llvm::ArrayRef<Label> labels) {
    llvm::SmallVector<const Label *> sorted;
    for (const Label &label : labels) {
      sorted.push_back(&label);
    }
    // This is a total order for the report, including prices whose exact comparison is unknown.
    // The choice below only treats proved comparisons as improvements.
    marble::sort(sorted, [&](const Label *left, const Label *right) {
      const auto order = content_.compare(*left->realization, *right->realization);
      return order < 0;
    });
    const Label *winner = nullptr;
    for (const Label *candidate : sorted) {
      if (winner == nullptr || compareHeadline(measure, [&](Coordinate coordinate) {
                                 return compareAtRoot(*candidate, *winner, coordinate);
                               }) < 0) {
        winner = candidate;
      }
    }
    return std::pair(std::move(sorted), winner);
  };
  const auto [sorted, leastAlpha] = ordered(HeadlineMeasure::alpha, frontier);
  for (const Label *label : sorted) {
    out.frontier.push_back(point(*label));
  }
  llvm::SmallPtrSet<const Realization *, 3> checked;
  for (const Label *winner :
       {leastAlpha, ordered(HeadlineMeasure::cost, frontier).second, ordered(HeadlineMeasure::gates, gates).second}) {
    if (winner != nullptr) {
      if (checked.insert(winner->realization.get()).second) {
        if (mlir::failed(selector_.checkPrices(winner->realization, true))) {
          return math::internal_error("An exact selection headline did not pass the whole-circuit price check");
        }
        ++work_.checked;
      }
      out.headlines.push_back(point(*winner));
    }
  }
  if (const auto &refusal = exact().context().meter_refusal()) {
    return std::unexpected(*refusal);
  }
  if (leastAlpha != nullptr && !cycleClasses_.empty()) {
    reportCycle(frontier, *leastAlpha, out);
  }
  return {};
}

} // namespace marble::select::exact_selection
