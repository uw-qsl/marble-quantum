#include "ExactSelectionBounds.h"

#include <algorithm>
#include <cstdint>

#include "marble/Support/Check.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
namespace {

using math::Rational;

enum class Measure : std::uint8_t { alpha, cost, gates, width, ancillas, peak };

struct Alternative {
  StageId result;
  llvm::SmallVector<StageId, 2> inputs;
  Op op;
  Rational scale;
  Rational constant;
};

Rational rationalOrZero(TargetPricing &prices, math::XId value) {
  return prices.exact().rational_at(value, {}, math::Powers::open).value_or(Rational(0));
}

Rational offerValue(TargetPricing &prices, const Price &floor, Measure measure) {
  if (measure == Measure::alpha) {
    return rationalOrZero(prices, floor.alpha);
  }
  const auto written = [&]() -> const math::Integer * {
    switch (measure) {
    case Measure::cost:
      return floor.cost.written();
    case Measure::gates:
      return floor.gates.written();
    case Measure::width:
      return floor.width.written();
    case Measure::ancillas:
      return floor.ancillas.written();
    case Measure::peak:
      return floor.peak.written();
    case Measure::alpha:
      return nullptr;
    }
  }();
  return written ? Rational(*written) : Rational(0);
}

Rational join(const Alternative &alternative, llvm::ArrayRef<std::optional<Rational>> values, Measure measure) {
  const auto &left = *values[alternative.inputs.front()];
  if (alternative.inputs.size() == 1) {
    return left * alternative.scale;
  }
  const auto &right = *values[alternative.inputs.back()];
  if (measure == Measure::peak || (measure == Measure::width && alternative.op == Op::add)) {
    return std::max(left, right);
  }
  if (measure == Measure::alpha && alternative.op != Op::add) {
    return left * right;
  }
  return left + right + alternative.constant;
}

// Knuth's generalization of Dijkstra. A join is ready once each of its operands has the
// least value. A ready join offers no less than each operand, so the queue settles each
// stage at its least value. Operations that can decrease a coordinate supply a constant floor.
std::expected<llvm::SmallVector<std::optional<Rational>, 0>, math::Error>
solve(TargetPricing &prices, const Plan &plan, Measure measure, llvm::ArrayRef<Price> offers,
      llvm::ArrayRef<bool> hasOffer, const llvm::SmallVectorImpl<bool> &mayBeZero, llvm::ArrayRef<bool> atLeastOne) {
  struct Entry {
    Rational value;
    StageId stage;
  };
  const auto larger = [](const Entry &a, const Entry &b) { return a.value > b.value; };
  marble::PriorityQueue<Entry, decltype(larger)> pending(larger);
  llvm::SmallVector<Alternative, 0> alternatives;
  llvm::SmallVector<std::size_t, 0> waiting;
  llvm::SmallVector<llvm::SmallVector<std::size_t, 2>, 0> readers(plan.stages.size());
  llvm::SmallVector<std::optional<Rational>, 0> values(plan.stages.size());
  const auto offer = [&](StageId stage, Rational value) {
    if (measure == Measure::alpha && atLeastOne[stage] && value < Rational(1)) {
      value = Rational(1);
    }
    pending.push({.value = binary64Below(value), .stage = stage});
  };
  const auto add = [&](StageId result, llvm::ArrayRef<StageId> inputs, Op op, Rational scale, Rational constant) {
    if (inputs.empty()) {
      offer(result, std::move(constant));
      return;
    }
    for (const auto input : inputs) {
      readers[input].push_back(alternatives.size());
    }
    alternatives.push_back({.result = result,
                            .inputs = llvm::to_vector<2>(inputs),
                            .op = op,
                            .scale = std::move(scale),
                            .constant = std::move(constant)});
    waiting.push_back(inputs.size());
  };

  for (const auto [id, stage] : llvm::enumerate(plan.stages)) {
    if (hasOffer[id]) {
      add(id, {}, Op::leaf, 1, offerValue(prices, offers[id], measure));
    }
    if (stage.op == Op::leaf) {
      for (const auto choice : stage.operands) {
        add(id, {choice}, Op::leaf, 1, 0);
      }
      continue;
    }
    if (measure == Measure::width && (stage.op == Op::matmul || stage.op == Op::kron)) {
      const auto width = prices.lowerDataWidth(stage);
      add(id, {}, stage.op, 1, width.written() ? Rational(*width.written()) : Rational(0));
      continue;
    }
    Rational multiplier(1);
    if (measure == Measure::alpha) {
      if (stage.op == Op::scale || stage.op == Op::sum) {
        const auto factor = prices.factorAt(stage);
        multiplier = factor ? rationalOrZero(prices, *factor) : Rational(0);
      }
      if (multiplier < Rational(1) ||
          ((stage.op == Op::kron || stage.op == Op::matmul) &&
           llvm::any_of(stage.operands, [&](StageId operand) { return !atLeastOne[operand]; }))) {
        add(id, {}, stage.op, 1, 0);
        continue;
      }
    }
    const bool sum = stage.op == Op::add;
    const bool preparesBranches =
        sum && measure == Measure::gates && provesNonemptyDataRegister(prices.lowerDataWidth(stage));
    const Rational overhead(preparesBranches ? 2 : sum && measure == Measure::ancillas ? 1 : 0);
    add(id, stage.operands, stage.op, std::move(multiplier), overhead);
    if (sum && measure != Measure::alpha) {
      for (const auto [side, child] : llvm::enumerate(stage.operands)) {
        if (mayBeZero[child]) {
          add(id, {stage.operands[1 - side]}, stage.op, 1, 0);
        }
      }
    }
  }

  while (!pending.empty()) {
    const auto entry = pending.top();
    pending.pop();
    if (values[entry.stage]) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(
        prices.exact().context().spend_ops(math::SaturatingCount(1), "checking exact selection bounds"));
    values[entry.stage] = entry.value;
    for (const auto alternative : readers[entry.stage]) {
      if (--waiting[alternative] == 0) {
        const auto &ready = alternatives[alternative];
        offer(ready.result, join(ready, values, measure));
      }
    }
  }
  return values;
}

// Failure of this property propagates up from offers and operations that can make
// a value below one. At a sum both operands must be able to fall below one.
llvm::SmallVector<bool, 0> proveAtLeastOne(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<Price> offers,
                                           llvm::ArrayRef<bool> hasOffer) {
  llvm::SmallVector<llvm::SmallVector<StageId, 2>, 0> readers(plan.stages.size());
  llvm::SmallVector<bool, 0> result(plan.stages.size(), true);
  llvm::SmallVector<StageId, 0> pending;
  const auto clear = [&](StageId id) {
    if (result[id]) {
      result[id] = false;
      pending.push_back(id);
    }
  };
  for (const auto [id, stage] : llvm::enumerate(plan.stages)) {
    for (const auto operand : stage.operands) {
      readers[operand].push_back(id);
    }
    if (hasOffer[id] && rationalOrZero(prices, offers[id].alpha) < Rational(1)) {
      clear(id);
    }
    if (stage.op == Op::scale || stage.op == Op::sum) {
      const auto factor = prices.factorAt(stage);
      if (!factor || rationalOrZero(prices, *factor) < Rational(1)) {
        clear(id);
      }
    }
  }
  while (!pending.empty()) {
    for (const auto reader : readers[pending.pop_back_val()]) {
      const auto &stage = plan.stages[reader];
      if (stage.op != Op::add || llvm::none_of(stage.operands, [&](StageId operand) { return result[operand]; })) {
        clear(reader);
      }
    }
  }
  return result;
}

} // namespace

Rational binary64Below(const Rational &value) {
  constexpr std::int64_t kSignificantBits = 53;
  constexpr std::int64_t kLeastExponent = -1074; // the smallest subnormal's
  constexpr std::int64_t kMaxExponent = 1023;    // DBL_MAX's leading bit
  if (value.sign() == 0) {
    return Rational(0);
  }
  // e = floor(log2 |value|): the bit lengths place it within one
  const Rational magnitude = math::abs(value);
  std::int64_t e =
      static_cast<std::int64_t>(magnitude.numerator_bits()) - static_cast<std::int64_t>(magnitude.denominator_bits());
  const auto twoTo = [](std::int64_t k) {
    return k >= 0 ? Rational(math::power2(static_cast<std::uint64_t>(k)))
                  : *Rational::fraction(math::Integer(1), math::power2(static_cast<std::uint64_t>(-k)));
  };
  if (magnitude < twoTo(e)) {
    --e;
  }
  const Rational largest =
      (Rational(math::power2(kSignificantBits)) - Rational(1)) * twoTo(kMaxExponent - (kSignificantBits - 1));
  if (e > kMaxExponent) {
    return value.sign() > 0 ? largest : -twoTo(e + 1); // a negative one past every double: the power of two below it
  }
  // the place of the last significant bit, as a double has it (fixed at 2^-1074 among the subnormals)
  const std::int64_t last = std::max(e - (kSignificantBits - 1), kLeastExponent);
  const math::Integer steps = math::floor(value * twoTo(-last));
  return Rational(steps) * twoTo(last);
}

std::expected<llvm::SmallVector<Price, 0>, math::Error> cycleFloors(TargetPricing &prices, const Plan &plan,
                                                                    const llvm::SmallVectorImpl<bool> &mayBeZero) {
  llvm::SmallVector<Price, 0> offers(plan.stages.size());
  llvm::SmallVector<bool, 0> hasOffer(plan.stages.size(), false);
  for (const auto [id, stage] : llvm::enumerate(plan.stages)) {
    for (const auto sources : {llvm::ArrayRef(stage.offers), llvm::ArrayRef(stage.written)}) {
      for (const auto &source : sources) {
        MARBLE_TRY(floor, prices.floorAcrossControls(*source));
        if (floor) {
          offers[id] = hasOffer[id] ? prices.lowerEnvelope(offers[id], *floor) : *floor;
          hasOffer[id] = true;
        }
      }
    }
  }
  const auto atLeastOne = proveAtLeastOne(prices, plan, offers, hasOffer);
  llvm::SmallVector<Price, 0> floors(plan.stages.size());
  constexpr std::array counts{std::pair{Measure::cost, &Price::cost}, std::pair{Measure::gates, &Price::gates},
                              std::pair{Measure::width, &Price::width}, std::pair{Measure::ancillas, &Price::ancillas},
                              std::pair{Measure::peak, &Price::peak}};
  for (const auto &[measure, field] : counts) {
    MARBLE_TRY(values, solve(prices, plan, measure, offers, hasOffer, mayBeZero, atLeastOne));
    for (const auto [id, value] : llvm::enumerate(values)) {
      if (value) {
        floors[id].*field = math::floor(*value);
      }
    }
  }
  MARBLE_TRY(alphas, solve(prices, plan, Measure::alpha, offers, hasOffer, mayBeZero, atLeastOne));
  math::OpenIntegers arithmetic(prices.exact());
  for (const auto [id, floor] : llvm::enumerate(floors)) {
    floor.alpha = prices.exact().number(alphas[id].value_or(Rational(0)));
    floor.qubits = arithmetic.sum(arithmetic.sum(floor.width, floor.ancillas), floor.peak);
    floor.positive = !mayBeZero[id];
    floor.efficient = true;
  }
  if (arithmetic.failure()) {
    return std::unexpected(*arithmetic.failure());
  }
  return floors;
}

} // namespace marble::select::exact_selection
