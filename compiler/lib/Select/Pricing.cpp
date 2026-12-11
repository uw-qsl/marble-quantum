// A candidate's values at the target sizes (Selector::values), composed from its parts' (Inventory.h's tallies and
// registers). Each node's counts are its parts' plus its own gates', under the controls it adds to its parts (one more
// under an LCU's branch), and its α at a target combines its parts' there. Pricing a candidate thus reads only values
// its parts already have, at every size: a count too long to write out is the expression that keeps its power open
// (math::OpenInteger), added to its parts' as a number is. costOf and alphaOf (Combinators.cpp) make the same costs as
// expressions in the parameters, from the same parts, for the candidates the report and lowering read. In every build
// each reported result's values are checked against them (Selector::checkPrices), and a headline's against its circuit
// (Pipeline.cpp's checkCounted).

#include "Selection.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <utility>

#include <map>

#include "Construct/Coupled.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace marble::select {

using math::Error;

namespace {

// A realization's value at target k made before (its memos), or null: a step reads such a part's value instead of
// visiting it as a child frame, and a call that finds it starts no walk.
template <class Value>
const Value *madeBefore(const std::vector<std::optional<Value>> &memo, std::size_t targets, std::size_t k) {
  return memo.size() == targets && memo[k].has_value() ? &*memo[k] : nullptr;
}
const Tally *tallyMadeBefore(const Realization &p, std::size_t targets, std::size_t k, unsigned extra,
                             unsigned branches, const TallyValuation *valuation = nullptr) {
  if (valuation != nullptr && p.op != Op::leaf) {
    const auto found = valuation->tallies.find({&p, extra, branches});
    return found == valuation->tallies.end() ? nullptr : &found->second;
  }
  if (p.tallies.size() != targets) {
    return nullptr;
  }
  const auto found = p.tallies[k].find({extra, branches});
  return found != p.tallies[k].end() ? &found->second : nullptr;
}
// Every part's value at target k made before, in order; none where a part's is not.
template <class Value>
std::optional<std::vector<Value>> partsMadeBefore(const Realization &p, std::size_t targets, std::size_t k,
                                                  std::vector<std::optional<Value>> Realization::*memo) {
  std::vector<Value> out;
  out.reserve(p.parts.size());
  for (const RealizationRef &q : p.parts) {
    const Value *known = madeBefore((*q).*memo, targets, k);
    if (known == nullptr) {
      return std::nullopt;
    }
    out.push_back(*known);
  }
  return out;
}
std::optional<std::vector<Tally>> partTalliesMadeBefore(const Realization &p, std::size_t targets, std::size_t k,
                                                        unsigned extra, unsigned branches) {
  std::vector<Tally> out;
  out.reserve(p.parts.size());
  for (std::size_t i = 0; i < p.parts.size(); ++i) {
    const Tally *known = tallyMadeBefore(*p.parts[i], targets, k, partControls(p.op, extra), p.branchesOf(i, branches));
    if (known == nullptr) {
      return std::nullopt;
    }
    out.push_back(*known);
  }
  return out;
}

} // namespace

std::expected<math::XId, Error> Selector::alphaAt(const Realization &p, std::size_t k) {
  if (const math::XId *known = madeBefore(p.alphaAt, targets_.size(), k)) {
    return *known;
  }
  if (std::optional<std::vector<math::XId>> parts = partsMadeBefore(p, targets_.size(), k, &Realization::alphaAt)) {
    return composePrice(p, k, 0, 0, {.alphas = llvm::ArrayRef(*parts)}).transform([](ComposedPrice price) {
      return price.alpha;
    });
  }
  return Traversal<std::expected<math::XId, Error>>::run(visit(&Selector::alphaAtStep, this, p, k));
}

Traversal<std::expected<math::XId, Error>> Selector::alphaAtStep(const Realization &p, std::size_t k) {
  if (const math::XId *known = madeBefore(p.alphaAt, targets_.size(), k)) {
    co_return *known;
  }
  std::vector<math::XId> parts;
  for (const RealizationRef &q : p.parts) {
    const math::XId *known = madeBefore(q->alphaAt, targets_.size(), k);
    MARBLE_CO_TRY(
        a, (known ? std::expected<math::XId, Error>(*known) : co_await visit(&Selector::alphaAtStep, this, *q, k)));
    parts.push_back(a);
  }
  co_return composePrice(p, k, 0, 0, {.alphas = llvm::ArrayRef(parts)}).transform([](ComposedPrice price) {
    return price.alpha;
  });
}

std::expected<Registers, Error> Selector::registersAt(const Realization &p, std::size_t k) {
  if (const Registers *known = madeBefore(p.registersAt, targets_.size(), k)) {
    return *known;
  }
  if (std::optional<std::vector<Registers>> parts = partsMadeBefore(p, targets_.size(), k, &Realization::registersAt)) {
    return composeRegisters(p, k, *parts).transform([](const Registers *registers) { return *registers; });
  }
  return Traversal<std::expected<Registers, Error>>::run(visit(&Selector::registersAtStep, this, p, k));
}

Traversal<std::expected<Registers, Error>> Selector::registersAtStep(const Realization &p, std::size_t k) {
  if (const Registers *known = madeBefore(p.registersAt, targets_.size(), k)) {
    co_return *known;
  }
  std::vector<Registers> parts;
  parts.reserve(p.parts.size());
  for (const RealizationRef &q : p.parts) {
    const Registers *known = madeBefore(q->registersAt, targets_.size(), k);
    MARBLE_CO_TRY(part, (known ? std::expected<Registers, Error>(*known)
                               : co_await visit(&Selector::registersAtStep, this, *q, k)));
    parts.push_back(part);
  }
  co_return composeRegisters(p, k, parts).transform([](const Registers *registers) { return *registers; });
}

std::expected<Registers, Error> Selector::ownRegistersAt(const Realization &p, std::size_t k, JoinPriceMemo *joinMemo) {
  auto &x = combine_.exact;
  if (joinMemo == nullptr) {
    return select::registersAt(x, p.own, targets_[k], memos_[k]);
  }
  if (const auto known = joinMemo->ownRegisters.find(p.serial.value); known != joinMemo->ownRegisters.end()) {
    return known->second;
  }
  Registers registers;
  MARBLE_ASSIGN_OR_RETURN(registers, select::registersAt(x, p.own, targets_[k], memos_[k]));
  keep(kKeptWords<decltype(joinMemo->ownRegisters)::value_type>);
  return joinMemo->ownRegisters.try_emplace(p.serial.value, std::move(registers)).first->second;
}

std::expected<const Registers *, Error> Selector::composeRegisters(const Realization &p, std::size_t k,
                                                                   llvm::ArrayRef<Registers> parts,
                                                                   JoinPriceMemo *joinMemo, Registers *transient) {
  auto &x = combine_.exact;
  if (transient == nullptr) {
    sized(p, p.registersAt);
  }
  math::OpenIntegers counts(x);
  Registers out;
  if (p.op == Op::leaf) {
    MARBLE_TRY(leaf, select::registersAt(x, p.leaf->inventory, targets_[k], memos_[k]));
    out = leaf;
  } else {
    for (const auto [index, part] : llvm::enumerate(parts)) {
      // side by side under ⊗, else the wider (Combinators.cpp's registersOf, Inventory.cpp's sequenced)
      out.width = index == 0         ? part.width
                  : p.op == Op::kron ? counts.sum(out.width, part.width)
                                     : counts.larger(out.width, part.width);
      out.ancillas = counts.sum(out.ancillas, part.ancillas);
    }
    // a − b where it is above 0, else 0
    const auto excess = [&](const math::OpenInteger &a, const math::OpenInteger &b) {
      return counts.larger(math::OpenInteger(), counts.difference(a, b));
    };
    if (p.op == Op::blocks && p.blocks.shared) { // the slots' register; parts' registers past their slots: ancillas
      MARBLE_TRY(slots, valueAt(x, p.register_, targets_[k], memos_[k]));
      MARBLE_TRY(past, valueAt(x, sharedPast(x, p), targets_[k], memos_[k]));
      out.ancillas = counts.sum(out.ancillas, past);
      out.width = slots;
    }
    if (p.op == Op::matmul) { // the right factor's registers past what it is given, ancillas (registersOf's matmul)
      MARBLE_TRY(right, valueAt(x, p.rightGiven, targets_[k], memos_[k]));
      MARBLE_TRY(left, valueAt(x, p.leftGiven, targets_[k], memos_[k]));
      out.ancillas = counts.sum(out.ancillas, excess(parts[1].width, right));
      out.width = counts.sum(right, excess(parts[0].width, left));
    }
    if (p.op == Op::kron) { // its own register; the parts' excess is fresh qubits that end in |0⟩: ancillas
      MARBLE_TRY(own, valueAt(x, p.register_, targets_[k], memos_[k]));
      out.ancillas = counts.sum(out.ancillas, counts.difference(out.width, own));
      out.width = own;
    }
    MARBLE_TRY(own, ownRegistersAt(p, k, joinMemo));
    MARBLE_TRY(plus, valueAt(x, p.widthPlus, targets_[k], memos_[k]));
    out.width = counts.sum(out.width, plus);
    out.ancillas = counts.sum(out.ancillas, own.ancillas);
  }
  if (counts.failure().has_value()) {
    return std::unexpected(*counts.failure());
  }
  if (transient != nullptr) {
    *transient = std::move(out);
    return transient;
  }
  return &p.registersAt[k].emplace(std::move(out));
}

math::XId TallyValuation::resolve(math::ExactExprs &exact, math::XId alpha) const {
  if (!names.found.empty() && exact.reads_found(alpha)) {
    return exact.at(alpha, names, math::Powers::open).value_or(alpha);
  }
  return alpha;
}

std::expected<Tally, Error> Selector::tallyAt(const Realization &p, std::size_t k, unsigned extra, unsigned branches,
                                              TallyValuation *valuation) {
  if (const Tally *known = tallyMadeBefore(p, targets_.size(), k, extra, branches, valuation)) {
    return *known;
  }
  if (valuation == nullptr) {
    if (const auto parts = partTalliesMadeBefore(p, targets_.size(), k, extra, branches)) {
      return tallyOfParts(p, k, extra, branches, *parts, nullptr);
    }
  }
  return Traversal<std::expected<Tally, Error>>::run(
      visit(&Selector::tallyAtStep, this, p, k, extra, branches, valuation));
}

Traversal<std::expected<Tally, Error>> Selector::tallyAtStep(const Realization &p, std::size_t k, unsigned extra,
                                                             unsigned branches, TallyValuation *valuation) {
  if (const Tally *known = tallyMadeBefore(p, targets_.size(), k, extra, branches, valuation)) {
    co_return *known;
  }
  const unsigned under = partControls(p.op, extra);
  std::vector<Tally> parts;
  parts.reserve(p.parts.size());
  for (std::size_t i = 0; i < p.parts.size(); ++i) {
    const unsigned partBranches = p.branchesOf(i, branches);
    const Tally *known = tallyMadeBefore(*p.parts[i], targets_.size(), k, under, partBranches, valuation);
    MARBLE_CO_ASSIGN_OR_RETURN(parts.emplace_back(), (known ? std::expected<Tally, Error>(*known)
                                                            : co_await visit(&Selector::tallyAtStep, this, *p.parts[i],
                                                                             k, under, partBranches, valuation)));
  }
  co_return tallyOfParts(p, k, extra, branches, parts, valuation);
}

std::expected<Tally, Error> Selector::tallyOfParts(const Realization &p, std::size_t k, unsigned extra,
                                                   unsigned branches, llvm::ArrayRef<Tally> parts,
                                                   TallyValuation *valuation) {
  const auto branchAlphas = [&]() -> std::expected<BranchAlphas, Error> {
    MARBLE_TRY(left, alphaAt(*p.parts[0], k));
    MARBLE_TRY(right, alphaAt(*p.parts[1], k));
    MARBLE_TRY(total, alphaAt(p, k));
    const auto resolve = [&](math::XId alpha) {
      return valuation == nullptr ? alpha : valuation->resolve(combine_.exact, alpha);
    };
    return BranchAlphas{.left = resolve(left), .right = resolve(right), .total = resolve(total)};
  };
  PriceReadings readings;
  const bool resolved = valuation != nullptr && p.op != Op::leaf;
  if (resolved) {
    ++valuation->compositions;
  }
  MARBLE_TRY(price, composePrice(p, k, extra, branches, {.tallies = parts, .readBranchAlphas = branchAlphas},
                                 resolved ? &readings : nullptr));
  if (resolved) {
    const auto [kept, made] = valuation->tallies.try_emplace({&p, extra, branches}, std::move(readings.tally));
    if (made) {
      keep(kKeptWords<decltype(valuation->tallies)::value_type>);
    }
    return kept->second;
  }
  return *price.tally;
}

std::expected<Tally, Error> Selector::branchTallyAt(const BranchAlphas &alphas, std::size_t target, unsigned extra,
                                                    JoinPriceMemo *memo) {
  auto &x = combine_.exact;
  const auto readAngle = [&]() -> std::optional<math::XId> {
    // Only a rotation that could be a multiple of π/4 needs its angle.
    if (genericBranch(x, alphas.left, alphas.right, alphas.total)) {
      return std::nullopt;
    }
    return branchAngle(x, alphas.left, alphas.total);
  };
  const auto count = [&](std::optional<math::XId> angle) {
    const auto zero = x.number(math::Rational(0));
    const Inventory branch{.groups = branchRotations(x, angle, x.number(math::Rational(1))),
                           .width = zero,
                           .ancillas = zero,
                           .temporaries = zero};
    return select::tallyAt(x, branch, extra, 0, targets_[target], memos_[target], combine_.model.countsCliffords());
  };
  if (memo == nullptr) {
    return count(readAngle());
  }

  const auto [angle, inserted] =
      memo->branchAngles.try_emplace({alphas.left.value, alphas.right.value, alphas.total.value});
  if (inserted) {
    keep(kKeptWords<decltype(memo->branchAngles)::value_type>);
    angle->second = readAngle();
  }
  // Every angle proved to be generic uses the same angle-less inventory.
  const auto key = std::pair(angle->second.value_or(math::XId{}).value, extra);
  if (const auto tallied = memo->branchTallies.find(key); tallied != memo->branchTallies.end()) {
    return tallied->second;
  }
  Tally tally;
  MARBLE_ASSIGN_OR_RETURN(tally, count(angle->second));
  keep(kKeptWords<decltype(memo->branchTallies)::value_type>);
  return memo->branchTallies.try_emplace(key, std::move(tally)).first->second;
}

std::expected<ComposedPrice, Error> Selector::composePrice(const Realization &p, std::size_t k, unsigned extra,
                                                           unsigned branches, OperandPrices operands,
                                                           PriceReadings *transient) {
  math::ExactExprs &x = combine_.exact;
  auto *joinMemo = operands.joinMemo;
  ComposedPrice price;
  if (operands.alphas) {
    const auto parts = *operands.alphas;
    if (transient == nullptr) {
      sized(p, p.alphaAt);
    }
    const auto alphaOf = [&]() -> std::expected<math::XId, Error> {
      switch (p.op) {
      case Op::leaf:
        return x.at(p.leaf->alpha, targets_[k], math::Powers::open);
      case Op::matmul:
      case Op::kron:
        // Keep a part's alpha squared again and again as one power.
        return x.mul_open(std::span(parts));
      case Op::add:
        return x.add(std::span(parts));
      case Op::sum:
      case Op::scale: {
        if (p.times == x.number(math::Rational(1))) {
          return parts.front();
        }
        MARBLE_TRY(times, x.at(p.times, targets_[k], math::Powers::open));
        return x.mul_open(times, parts.front());
      }
      case Op::dsum:
        return parts.front();
      case Op::blocks:
        return x.at(p.blocks.alpha, targets_[k], math::Powers::open);
      case Op::coupled: {
        MARBLE_TRY(core, x.at(p.coupling->core.alpha, targets_[k], math::Powers::open));
        return x.max(core, parts.front());
      }
      }
      return parts.front();
    };
    const auto readAlpha = [&]() -> std::expected<math::XId, Error> {
      if (joinMemo == nullptr || p.op == Op::dsum) {
        return alphaOf();
      }
      const auto key = std::tuple(p.serial.value, parts.front().value, parts.size() == 2 ? parts.back().value : 0U);
      if (const auto known = joinMemo->alphas.find(key); known != joinMemo->alphas.end()) {
        return known->second;
      }
      MARBLE_TRY(alpha, alphaOf());
      keep(kKeptWords<decltype(joinMemo->alphas)::value_type>);
      return joinMemo->alphas.try_emplace(key, alpha).first->second;
    };
    MARBLE_TRY(alpha, readAlpha());
    if (const auto &refusal = x.context().meter_refusal()) {
      return std::unexpected(*refusal);
    }
    if (transient == nullptr && alpha != math::XId{}) {
      p.alphaAt[k] = alpha;
    }
    price.alpha = alpha;
  }
  if (operands.registers) {
    MARBLE_ASSIGN_OR_RETURN(price.registers, composeRegisters(p, k, *operands.registers, joinMemo,
                                                              transient == nullptr ? nullptr : &transient->registers));
  }
  if (operands.tallies) {
    const auto parts = *operands.tallies;
    if (transient == nullptr) {
      sized(p, p.tallies);
    }
    const bool cliffords = combine_.model.countsCliffords(); // their tally only where the model counts them
    math::OpenIntegers counts(x);
    Tally out;
    if (p.op == Op::leaf) {
      MARBLE_TRY(leaf, select::tallyAt(x, p.leaf->inventory, extra, branches, targets_[k], memos_[k], cliffords));
      MARBLE_TRY(registers, select::registersAt(x, p.leaf->inventory, targets_[k], memos_[k]));
      out = withPeak(counts, leaf, registers);
    } else {
      add(counts, out, std::span<const Tally>(parts.data(), parts.size()));
      if (p.op == Op::blocks) {
        // a term or a level adder runs under [T = k] with the term register's chain live beside it, and each AND has
        // its own ladder under the controls in force; the peak of the node's whole inventory (peakOf) bounds this
        const Inventory &all = inventoryOf(x, p);
        MARBLE_TRY(whole, select::tallyAt(x, all, extra, 0, targets_[k], memos_[k], cliffords));
        MARBLE_TRY(held, select::registersAt(x, all, targets_[k], memos_[k]));
        out.peak = withPeak(counts, whole, held).peak;
      }
      const auto readOwnTally = [&]() -> std::expected<Tally, Error> {
        const auto key = std::pair(p.serial.value, extra);
        if (joinMemo != nullptr) {
          if (const auto known = joinMemo->ownTallies.find(key); known != joinMemo->ownTallies.end()) {
            return known->second;
          }
        }
        Tally own;
        MARBLE_ASSIGN_OR_RETURN(own,
                                select::tallyAt(x, intolerant(p.own), extra, 0, targets_[k], memos_[k], cliffords));
        MARBLE_TRY(held, ownRegistersAt(p, k, joinMemo));
        auto tallied = withPeak(counts, std::move(own), held);
        if (joinMemo != nullptr && !counts.failure() && joinMemo->ownTallies.try_emplace(key, tallied).second) {
          keep(kKeptWords<decltype(joinMemo->ownTallies)::value_type>);
        }
        return tallied;
      };
      MARBLE_TRY(own, readOwnTally());
      add(counts, out, own);
      bool preparesBranches = p.op == Op::add;
      if (preparesBranches && parts[0].gates.is_zero() && parts[1].gates.is_zero()) {
        // Both branches encode the scalar identity if the sum has no data qubits.
        if (price.registers != nullptr) {
          preparesBranches = !price.registers->width.is_zero();
        } else {
          MARBLE_TRY(registers, registersAt(p, k));
          preparesBranches = !registers.width.is_zero();
        }
      }
      if (preparesBranches) { // the branch qubit's Ry(θ) and Ry(−θ), θ = 2·arccos(√(α/S)) at this target
        BranchAlphas alphas;
        if (operands.alphas) {
          alphas = {.left = (*operands.alphas)[0], .right = (*operands.alphas)[1], .total = price.alpha};
        } else {
          MARBLE_ASSIGN_OR_RETURN(alphas, operands.readBranchAlphas());
        }
        MARBLE_TRY(rotations, branchTallyAt(alphas, k, extra, joinMemo));
        add(counts, out, withPeak(counts, rotations, Registers{}));
      }
    }
    if (counts.failure().has_value()) {
      return std::unexpected(*counts.failure());
    }
    if (transient != nullptr) {
      transient->tally = std::move(out);
      price.tally = &transient->tally;
    } else {
      const auto [kept, made] = p.tallies[k].try_emplace(std::pair(extra, branches), std::move(out));
      if (made && p.storageCharged) {
        keep(kCacheEntryWords<Tally>);
      }
      price.tally = &kept->second;
    }
  }
  return price;
}

const std::optional<construct::MissingPrice> &Selector::missingPriceAt(const Realization &p, std::size_t k) {
  if (const std::optional<construct::MissingPrice> *known = madeBefore(p.missingPrices, targets_.size(), k)) {
    return *known;
  }
  if (const std::optional<construct::MissingPrice> *made = missingPriceOfParts(p, k)) {
    return *made;
  }
  return *Traversal<const std::optional<construct::MissingPrice> *>::run(
      visit(&Selector::missingPriceAtStep, this, p, k));
}

const std::optional<construct::MissingPrice> *Selector::missingPriceOfParts(const Realization &p, std::size_t k) {
  std::optional<construct::MissingPrice> why;
  if (p.op == Op::leaf) {
    why = p.leaf->construction->missingPrice(combine_.exact, targets_[k], *p.leaf);
  }
  for (std::size_t j = 0; j < p.parts.size() && !why; ++j) {
    const std::optional<construct::MissingPrice> *known = madeBefore(p.parts[j]->missingPrices, targets_.size(), k);
    if (known == nullptr) {
      return nullptr;
    }
    why = *known;
  }
  sized(p, p.missingPrices);
  p.missingPrices[k] = std::move(why);
  return &*p.missingPrices[k];
}

Traversal<const std::optional<construct::MissingPrice> *> Selector::missingPriceAtStep(const Realization &p,
                                                                                       std::size_t k) {
  sized(p, p.missingPrices);
  if (!p.missingPrices[k].has_value()) {
    std::optional<construct::MissingPrice> why;
    if (p.op == Op::leaf) {
      why = p.leaf->construction->missingPrice(combine_.exact, targets_[k], *p.leaf);
    }
    for (std::size_t j = 0; j < p.parts.size() && !why; ++j) {
      const std::optional<construct::MissingPrice> *known = madeBefore(p.parts[j]->missingPrices, targets_.size(), k);
      why = known ? *known : *co_await visit(&Selector::missingPriceAtStep, this, *p.parts[j], k);
    }
    p.missingPrices[k] = std::move(why);
  }
  co_return &*p.missingPrices[k];
}

std::expected<Values::RotationCounts, math::Error> Values::rotationCountsAt(std::size_t k) const {
  if (k >= rotationCounts.size()) {
    return math::internal_error(std::format("The candidate is missing rotation counts at target {}", k));
  }
  return rotationCounts[k];
}

std::expected<void, math::Error> Values::keepRotationBound(std::size_t k) const {
  MARBLE_RETURN_IF_ERROR(rotationCountsAt(k));
  rotationCounts[k] = RotationCounts::upperBound;
  return {};
}

std::optional<Enclosure> enclosureOf(math::ExactExprs &x, math::XId c) {
  const std::optional<math::RealBall> ball = x.real_ball(c);
  if (!ball) {
    return std::nullopt;
  }
  return Enclosure(math::Dyadic::lower_end(*ball), math::Dyadic::upper_end(*ball));
}

Enclosure countEnclosure(math::ExactExprs &x, const math::OpenInteger &count) {
  if (const math::Integer *digits = count.written(); digits != nullptr) {
    return {math::Dyadic::of(*digits), math::Dyadic::of(*digits)};
  }
  math::OpenIntegers counts(x);
  if (const std::optional<Enclosure> ball = enclosureOf(x, counts.expression(count))) {
    return *ball;
  }
  return {math::Dyadic::negative_infinity(), math::Dyadic::infinity()};
}

std::optional<math::Dyadic> countPlace(math::ExactExprs &x, const math::OpenInteger &count) {
  if (const math::Integer *digits = count.written(); digits != nullptr) {
    return digits->bits() <= kCountPlaceBits ? math::Dyadic::of(*digits) : math::Dyadic::infinity();
  }
  // the bound is kept open as the count is: no long number is written to place it
  math::OpenIntegers counts(x);
  const math::XId top = x.pow_open(x.number(math::Rational(2)), x.number(math::Rational(kCountPlaceBits)));
  return x.less(counts.expression(count), top) == math::Truth::no ? std::optional(math::Dyadic::infinity())
                                                                  : std::nullopt;
}

std::expected<void, math::Error> Values::checkTargets(std::size_t targets) const {
  const auto extents =
      std::to_array<std::pair<std::string_view, std::size_t>>({{"open", open.size()},
                                                               {"α", alpha.size()},
                                                               {"α bound", alphaBounds.size()},
                                                               {"T", t.size()},
                                                               {"R", r.size()},
                                                               {"rotation count", rotationCounts.size()},
                                                               {"qubit", qubits.size()},
                                                               {"gate", gates.size()},
                                                               {"Clifford", cliffords.size()},
                                                               {"missing price", past.size()},
                                                               {"α-only", alphaOnly.size()},
                                                               {"open count", openCounts.size()},
                                                               {"count claim", countsAreExact.size()}});
  for (const auto &[field, entries] : extents) {
    if (entries != targets) {
      return math::internal_error(
          std::format("The candidate has {} {} entries for {} target sizes", entries, field, targets));
    }
  }
  return {};
}

mlir::FailureOr<const Values *> Selector::values(const RealizationRef &p) {
  const auto check = [&](const Values &priced) -> mlir::LogicalResult {
    if (const auto extent = priced.checkTargets(targets_.size()); !extent) {
      return reportInternalError(p->op == Op::leaf ? seeded_.terms->origin(p->piece) : seeded_.terms->here(),
                                 "pricing the candidate", extent.error(), combine_.model.name(), targets_);
    }
    return mlir::success();
  };
  if (p->values.has_value()) {
    MARBLE_CHECK_OK(check(*p->values));
    return &*p->values;
  }
  const math::MeterSite site(
      queries().context(),
      {.stage = "pricing",
       .ruleOrConstruction = p->op == Op::leaf ? p->leaf->construction->name() : "combined circuit"});
  memos_.resize(targets_.size());
  Values out;
  const std::size_t count = targets_.size();
  out.alpha.resize(count);
  out.alphaBounds.resize(count);
  out.open.resize(count);
  out.t.resize(count);
  out.r.resize(count);
  out.qubits.resize(count);
  out.gates.resize(count);
  out.cliffords.resize(count);
  out.rotationCounts.resize(count);
  out.past.resize(count);
  out.alphaOnly.resize(count);
  out.openCounts.resize(count);
  out.countsAreExact.resize(count);
  for (const std::size_t k : targetOrder_) {
    // A price past the shared work allowance leaves that target's value unknown (Selector::atSize).
    std::optional<Error> cut;
    std::optional<std::string> past;
    GateCounts counts;
    bool boundedRotations = false;
    std::optional<math::XId> alphaPriced; // α alone, where the costs are past a budget
    bool countsAreExact = false;          // the counts' claim at the size, read with the prices
    std::optional<Values::Counts> open;   // and the counts, where one of them is kept open
    std::pair<math::XId, std::optional<Enclosure>> alpha{combine_.exact.number(math::Rational(0)), std::nullopt};
    if (const auto &why = missingPriceAt(*p, k)) {
      past = why->reason();
    } else if (mlir::failed(atSize(
                   k,
                   [&]() -> mlir::LogicalResult {
                     std::expected<math::XId, Error> a = alphaAt(*p, k);
                     if (a && !combine_.exact.context().meter_refused()) {
                       alphaPriced = *a;
                     }
                     std::expected<Tally, Error> tally = tallyAt(*p, k, 0);
                     std::expected<Registers, Error> registers = registersAt(*p, k);
                     math::OpenIntegers arithmetic(combine_.exact);
                     if (tally.has_value() && registers.has_value()) {
                       counts = countsOf(arithmetic, *tally, *registers);
                     }
                     for (const Error *e : std::initializer_list<const Error *>{
                              a.has_value() ? nullptr : &a.error(), tally.has_value() ? nullptr : &tally.error(),
                              registers.has_value() ? nullptr : &registers.error(),
                              arithmetic.failure().has_value() ? &*arithmetic.failure() : nullptr}) {
                       if (e != nullptr && e->code == math::ErrorCode::budget_exceeded) {
                         past = past.value_or("a value past a budget: " + e->message);
                       } else if (e != nullptr && math::implementation_fault(e->code)) {
                         return reportInternalError(seeded_.terms->here(), "pricing a realization", *e,
                                                    combine_.model.name(), targets_);
                       } else if (e != nullptr) {
                         return mlir::emitError(seeded_.terms->here()) << "cannot price a realization: " << e->message;
                       }
                     }
                     if (past) {
                       return mlir::success();
                     }
                     const math::OpenInteger *keptOpen = nullptr; // the first count too long to write out
                     for (const math::OpenInteger *count :
                          {&counts.t, &counts.r, &counts.qubits, &counts.gates, &counts.cliffords}) {
                       if (keptOpen == nullptr && count->written() == nullptr) {
                         keptOpen = count;
                       }
                     }
                     alpha = interned(k, *a);
                     if (keptOpen == nullptr) {
                       boundedRotations = !tally->exactRotations;
                       return mlir::success();
                     }
                     // The size has no numbers to report, as that count's evaluation to a number says it. Its counts
                     // are still values: dominance, the bounds and the frontier's index order the candidate by them.
                     const std::expected<math::Rational, Error> number =
                         combine_.exact.rational_at(arithmetic.expression(*keptOpen), targets_[k], math::Powers::open);
                     past =
                         "a value past a budget: " +
                         (number.has_value() ? std::string("a count kept as an expression") : number.error().message);
                     open = Values::Counts{.t = counts.t,
                                           .r = counts.r,
                                           .qubits = counts.qubits,
                                           .gates = counts.gates,
                                           .cliffords = counts.cliffords};
                     if (alphaPriced.has_value()) {
                       alphaPriced = alpha.first; // one expression for one value, as the written sizes' α
                     }
                     return mlir::success();
                   },
                   &cut))) {
      return mlir::failure();
    }
    out.rotationCounts[k] = boundedRotations ? Values::RotationCounts::pending : Values::RotationCounts::decided;
    if (cut.has_value()) { // the size's guard stopped pricing: record the refusal and leave its values unknown
      dropped(*cut);
      past = past.value_or("a value past a budget: " + cut->message);
    }
    // The counts' claim at the size, read once with its prices (CountClaim.h): the one reading that the ties of the
    // ladder (exact counts before upper bounds), the report's countsAre and lowering's check of a written circuit use,
    // so no later scope can weaken it. A claim stated exact or a bound needs no work; a conditional one reads its
    // conditions in a scope of its own, so that a stop there leaves the size's values standing with upper bounds, and
    // what stopped it is kept for the report's pricing warning.
    if (!past.has_value()) {
      countsAreExact = p->countClaim.exactAtEverySize();
      if (!countsAreExact && !p->countClaim.boundAtEverySize()) {
        math::BudgetStops::Causes stops;
        const math::BudgetStops observer(combine_.exact.context(), stops);
        std::optional<Error> claimCut;
        if (mlir::failed(atSize(
                k,
                [&]() -> mlir::LogicalResult {
                  const std::expected<CountClaimAtSize, Error> claim = p->countClaim.at(combine_.exact, targets_[k]);
                  if (!claim) {
                    return reportInternalError(seeded_.terms->here(), "reading a result's count claim", claim.error(),
                                               combine_.model.name(), targets_);
                  }
                  countsAreExact = isExact(*claim);
                  return mlir::success();
                },
                &claimCut))) {
          return mlir::failure();
        }
        if (claimCut) {
          countsAreExact = false;
        }
        if (!countsAreExact && !stops.empty()) {
          out.claimStops.emplace(k, std::move(stops));
        }
      }
    }
    if (past.has_value()) {
      const bool priced = alphaPriced.has_value() && past->starts_with("a value past a budget");
      out.alphaOnly[k] = priced;
      out.openCounts[k] = priced ? open : std::nullopt;
      out.alpha[k] = priced ? *alphaPriced : combine_.exact.number(math::Rational(0));
      if (priced && open.has_value()) {
        out.alphaBounds[k] = alpha.second; // its place in the frontier's index, beside its counts
      }
      // α alone was priced (the costs are past a budget): open if it reads a found bound
      out.open[k] = !priced || !combine_.exact.reads_found(*alphaPriced) ? Values::Open::none
                    : !p->holdsFallback                                  ? Values::Open::unordered
                                                                         : Values::Open::last;
      out.past[k] = std::move(past);
      continue;
    }
    out.alpha[k] = alpha.first;
    out.alphaBounds[k] = alpha.second;
    const bool reads = combine_.exact.reads_found(alpha.first);
    out.found = out.found || reads;
    out.open[k] = !reads ? Values::Open::none : !p->holdsFallback ? Values::Open::unordered : Values::Open::last;
    out.t[k] = *counts.t.written(); // every count is written here: a size with one kept open is `past` above
    out.r[k] = *counts.r.written();
    out.qubits[k] = *counts.qubits.written();
    out.gates[k] = *counts.gates.written();
    out.cliffords[k] = *counts.cliffords.written();
    out.countsAreExact[k] = countsAreExact;
  }
  MARBLE_CHECK_OK(check(out));
  if (p->storageCharged) { // refused, the values are not kept, and the refusal is this pricing's
    if (const auto kept = combine_.exact.context().try_keep_storage(out.words()); !kept) {
      return reportInternalError(seeded_.terms->here(), "pricing the candidate", kept.error(), combine_.model.name(),
                                 targets_);
    }
  }
  p->values = std::move(out);
  return &*p->values;
}

// Two routes to one value give two expressions of it (3·(3·√5) and 9·√5) whose enclosures overlap, so dominance would
// have to decide their equality exactly, by their difference, at every comparison. Instead each value is looked up once
// among the earlier values at its size, in their order by value, and an equal one is that value's expression from then
// on. The order is decided exactly, so a value is found among n in about log n comparisons however close the values
// are: two numbers by their digits (equal numbers are one expression already), other values by math's enclosures at
// its precisions and past them exactly. A value some comparison leaves undecided is kept apart and compared with every
// later one (ValueOrder.h).
std::optional<bool> Selector::Interned::ByValue::operator()(math::XId a, math::XId b) const {
  math::ExactExprs &x = *exact;
  // two values apart by their balls need nothing more (two numbers are compared by their digits below)
  if (x.node(a).op != math::XOp::number || x.node(b).op != math::XOp::number) {
    if (const std::optional<std::strong_ordering> apart = x.order_by_balls(a, b)) {
      return *apart == std::strong_ordering::less;
    }
  }
  const math::Truth equal = x.equals(a, b);
  if (equal != math::Truth::no) {
    return equal == math::Truth::yes ? std::optional(false) : std::nullopt;
  }
  const math::Truth less = x.less(a, b);
  return less == math::Truth::unknown ? std::nullopt : std::optional(less == math::Truth::yes);
}

std::pair<math::XId, std::optional<Enclosure>> Selector::interned(std::size_t k, math::XId alpha) {
  math::ExactExprs &x = combine_.exact;
  while (interned_.size() < targets_.size()) {
    interned_.push_back(std::make_unique<Interned>(x));
  }
  // a value read at a point only (a found bound), or one math does not decide real, is kept as it is
  if (!x.closed(alpha) || (x.node(alpha).op != math::XOp::number && x.is_real(alpha) != math::Truth::yes)) {
    return {alpha, enclosureOf(x, alpha)};
  }
  Interned &known = *interned_[k];
  // while every value interned here is a number, each is its value's one expression (make interns a number by its
  // value): kept once, compared with nothing; the first other value places them in order, once. What is kept is paid
  // for as storage, as selection keeps it to its end.
  const bool number = x.node(alpha).op == math::XOp::number;
  if (!known.ordering) {
    if (number) {
      if (known.numbers.insert(alpha.value)) {
        x.context().keep_storage(Interned::kNumberWords);
      }
      return {alpha, enclosureOf(x, alpha)};
    }
    known.ordering = true;
    for (const std::uint32_t earlier : std::exchange(known.numbers, {})) {
      // two numbers' order is always decided
      x.context().keep_storage(known.values.keep(math::XId{earlier}).words);
    }
  }
  const auto kept = known.values.keep(alpha);
  if (kept.words != 0) {
    x.context().keep_storage(kept.words);
  }
  return {kept.value, enclosureOf(x, kept.value)};
}

mlir::LogicalResult Selector::checkPrices(const RealizationRef &p, bool whole) {
  math::ExactExprs &x = combine_.exact;
  const std::optional<const Values *> v = values(p);
  if (!v) {
    return mlir::failure();
  }
  // a headline's costs, once more from its whole inventory (the lemma lowering checks its circuit against): the parts'
  // composition (costOf, tallyAt) against the inventory's (inventoryOf); the Cliffords too where the model counts them
  std::optional<GateCost> parts;
  std::optional<GateCost> flat;
  std::optional<math::XId> inventoryCliffords;
  const bool cliffords = combine_.model.countsCliffords();
  const auto mismatch = [&](std::string_view reason) {
    return reportInternalError(seeded_.terms->here(), "checking a realization's prices",
                               math::internal_error(reason).error(), combine_.model.name(), targets_);
  };
  const auto checkAt = [&](std::size_t k) -> mlir::LogicalResult {
    if (!parts) {
      const math::BudgetCuts cuts(x.context());
      const GateCost cost = select::costOf(x, *p);
      if (cuts.seen()) {
        return mlir::success();
      }
      parts = cost;
    }
    const GateCost &cost = *parts;
    // The symbolic inventory is common to the sizes. Share its check expressions once a size completes them.
    if (whole && !flat) {
      const math::BudgetCuts cuts(x.context());
      const Inventory &inventory = inventoryOf(x, *p);
      const GateCost inventoryCost = select::costOf(x, inventory, 0);
      const auto countedCliffords = cliffords ? std::optional(select::cliffordsOf(x, inventory, 0)) : std::nullopt;
      if (cuts.seen()) {
        return mlir::success();
      }
      flat = inventoryCost;
      inventoryCliffords = countedCliffords;
    }
    const std::optional<math::XId> partsCliffords = cliffords ? std::optional(cliffordsOf(x, *p)) : std::nullopt;
    const std::expected<math::XId, Error> alpha = x.at(alphaOf(x, *p), targets_[k], math::Powers::open);
    const std::expected<math::Integer, Error> t = x.count(cost.t, targets_[k], math::Powers::open);
    const std::expected<math::Integer, Error> r = x.count(cost.r, targets_[k], math::Powers::open);
    const std::expected<math::Integer, Error> q = x.count(cost.qubits, targets_[k], math::Powers::open);
    const std::expected<math::Integer, Error> g = x.count(cost.gates, targets_[k], math::Powers::open);
    const std::expected<math::Integer, Error> c = partsCliffords
                                                      ? x.count(*partsCliffords, targets_[k], math::Powers::open)
                                                      : std::expected<math::Integer, Error>((*v)->cliffords[k]);
    const auto reportCheckFault = [&](const auto &checked) {
      if (!checked && math::implementation_fault(checked.error().code)) {
        return reportInternalError(seeded_.terms->here(), "checking a realization's prices", checked.error(),
                                   combine_.model.name(), targets_);
      }
      return mlir::success();
    };
    if (inventoryCliffords && c) {
      const std::expected<math::Integer, Error> fc = x.count(*inventoryCliffords, targets_[k], math::Powers::open);
      MARBLE_CHECK_OK(reportCheckFault(fc));
      if (fc && *fc != *c) {
        return mismatch(
            std::format("a headline's Cliffords from its parts differ from its inventory's at target {} ({} "
                        "and {})",
                        k, c->text(), fc->text()));
      }
    }
    if (flat && t && r && g) {
      const std::expected<math::Integer, Error> ft = x.count(flat->t, targets_[k], math::Powers::open);
      const std::expected<math::Integer, Error> fr = x.count(flat->r, targets_[k], math::Powers::open);
      const std::expected<math::Integer, Error> fg = x.count(flat->gates, targets_[k], math::Powers::open);
      MARBLE_CHECK_OK(reportCheckFault(ft));
      MARBLE_CHECK_OK(reportCheckFault(fr));
      MARBLE_CHECK_OK(reportCheckFault(fg));
      if (ft && fr && fg && (*ft != *t || *fr != *r || *fg != *g)) {
        return mismatch(std::format("a headline's costs from its parts differ from its inventory's at target {} (T {} "
                                    "and {}, R {} and {}, gates {} and {})",
                                    k, t->text(), ft->text(), r->text(), fr->text(), g->text(), fg->text()));
      }
    }
    bool unchecked = false; // expressions past a budget at this size have no value there, so nothing to check
    for (const Error *e : {alpha ? nullptr : &alpha.error(), t ? nullptr : &t.error(), r ? nullptr : &r.error(),
                           q ? nullptr : &q.error(), g ? nullptr : &g.error(), c ? nullptr : &c.error()}) {
      if (e != nullptr && e->code == math::ErrorCode::budget_exceeded) {
        unchecked = true;
      } else if (e != nullptr && math::implementation_fault(e->code)) {
        return reportInternalError(seeded_.terms->here(), "checking a realization's prices", *e, combine_.model.name(),
                                   targets_);
      } else if (e != nullptr) {
        return mlir::emitError(seeded_.terms->here()) << "cannot check a realization's prices: " << e->message;
      }
    }
    if (unchecked || x.context().meter_refused()) {
      return mlir::success();
    }
    // a found α is open on both routes until lowering: its parts' order, not its value, is checked by lowering
    const math::BudgetCuts cuts(x.context());
    const math::Truth equal = x.reads_found(*alpha) ? math::Truth::yes : x.equals(*alpha, (*v)->alpha[k]);
    const bool alphaDiffers = equal == math::Truth::no || (equal == math::Truth::unknown && !cuts.seen());
    bool rotationsDiffer = *t != (*v)->t[k] || *r != (*v)->r[k] || *c != (*v)->cliffords[k];
    const std::expected<Values::RotationCounts, math::Error> rotationCounts = (*v)->rotationCountsAt(k);
    if (!rotationCounts) {
      return reportInternalError(seeded_.terms->here(), "checking a realization's prices", rotationCounts.error(),
                                 combine_.model.name(), targets_);
    }
    if (rotationsDiffer && *rotationCounts != Values::RotationCounts::decided && !(*t < (*v)->t[k]) &&
        !((*v)->r[k] < *r) &&
        !(combine_.model.cost((*v)->t[k], (*v)->r[k], (*v)->cliffords[k]) < combine_.model.cost(*t, *r, *c))) {
      if (const std::expected<void, math::Error> bound = (*v)->keepRotationBound(k); !bound) {
        return reportInternalError(seeded_.terms->here(), "checking a realization's prices", bound.error(),
                                   combine_.model.name(), targets_);
      }
      rotationsDiffer = false;
    }
    if (alphaDiffers || rotationsDiffer || *q != (*v)->qubits[k] || *g != (*v)->gates[k]) {
      return mismatch(
          std::format("a realization's values from its parts differ from its costs as expressions at "
                      "target {} (T {} and {}, R {} and {}, qubits {} and {}, gates {} and {}, Cliffords {} and {})",
                      k, t->text(), (*v)->t[k].text(), r->text(), (*v)->r[k].text(), q->text(), (*v)->qubits[k].text(),
                      g->text(), (*v)->gates[k].text(), c->text(), (*v)->cliffords[k].text()));
    }
    return mlir::success();
  };
  for (const std::size_t k : targetOrder_) {
    if (!(*v)->past[k]) {
      std::optional<Error> cut;
      if (mlir::failed(atSize(k, [&] { return checkAt(k); }, &cut))) {
        return mlir::failure();
      }
    }
  }
  return mlir::success();
}

std::uint64_t keptWords(const Realization &p) {
  std::uint64_t words = kRealizationWords + (p.values ? p.values->words() : 0) +
                        (p.localContent ? p.localContent->words() : 0) +
                        (kKeptWords<decltype(p.parts)::value_type> * p.parts.size()) +
                        (kKeptWords<decltype(p.alphaAt)::value_type> * p.alphaAt.size()) +
                        (kKeptWords<decltype(p.tallies)::value_type> * p.tallies.size()) +
                        (kKeptWords<decltype(p.registersAt)::value_type> * p.registersAt.size()) +
                        (kKeptWords<decltype(p.missingPrices)::value_type> * p.missingPrices.size());
  for (const auto &byControls : p.tallies) {
    words += byControls.size() * kCacheEntryWords<Tally>;
  }
  return words + ((p.peaks.size() + p.cliffords.size()) * kCacheEntryWords<math::XId>)+(p.costs.size() *
                                                                                        kCacheEntryWords<GateCost>);
}

FirstKept firstKept(const Realization &p) {
  FirstKept out;
  llvm::SmallPtrSet<const Realization *, 8> seen;
  std::vector<const Realization *> open{&p}; // the realizations below it, walked without a native call per level
  while (!open.empty()) {
    const Realization *next = open.back();
    open.pop_back();
    if (next->storageCharged || !seen.insert(next).second) {
      continue;
    }
    out.realizations.push_back(next);
    out.words += keptWords(*next);
    for (const RealizationRef &part : next->parts) {
      open.push_back(part.get());
    }
  }
  return out;
}

std::expected<void, math::Error> payForKeeping(const Realization &p, std::uint64_t place,
                                               const math::Context &account) {
  const FirstKept first = firstKept(p);
  MARBLE_RETURN_IF_ERROR(account.try_keep_storage(first.words + place));
  for (const Realization *r : first.realizations) {
    r->storageCharged = true;
  }
  return {};
}

} // namespace marble::select
