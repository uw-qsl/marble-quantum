#include "ExactSelection.h"

#include "marble/Support/Check.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
namespace {

using ClassOffers = llvm::DenseMap<std::uint32_t, Labels>;

constexpr std::string_view kEnumeratingReference = "enumerating exact selection reference offers";

// The reference charges a step for each record, independent of its representation.
std::expected<void, math::Error> chargeReferenceWork(const math::Context &context,
                                                     math::SaturatingCount records = math::SaturatingCount(1)) {
  return context.spend_ops(records * math::kStepOps, kEnumeratingReference);
}

math::SaturatingCount derivationSteps(const TargetPricing &prices) {
  return math::SaturatingCount(prices.targetCount()) + 1;
}

std::expected<void, math::Error> offer(TargetPricing &prices, Labels &out, RealizationRef realization,
                                       std::size_t componentSteps = 0) {
  MARBLE_RETURN_IF_ERROR(chargeReferenceWork(prices.exact().context()));
  std::optional<Label> priced;
  MARBLE_ASSIGN_OR_RETURN(priced, prices.price(std::move(realization), {}));
  if (priced) {
    out.push_back({.realization = priced->realization, .price = priced->price, .componentSteps = componentSteps});
  }
  return {};
}

std::expected<void, math::Error> offerCombination(Combine &combine, const saturate::Seeded &seeded,
                                                  TargetPricing &prices, Labels &out, const Stage &stage,
                                                  llvm::ArrayRef<RealizationRef> operands, std::size_t componentSteps) {
  const auto records = derivationSteps(prices) + operands.size();
  MARBLE_RETURN_IF_ERROR(chargeReferenceWork(prices.exact().context(), records));
  if (operands.size() == 2) {
    ++prices.work().pairOffers;
  }
  auto candidate = assemble(combine, seeded, stage, operands);
  if (mlir::failed(candidate)) {
    if (const auto &refusal = combine.exact.context().meter_refusal()) {
      return std::unexpected(*refusal);
    }
    return math::internal_error("An exact selection reference combination could not be assembled");
  }
  return offer(prices, out, *std::move(candidate), componentSteps);
}

std::expected<void, math::Error> join(const Labels &left, const Labels &right, Op op, saturate::ClassId cls,
                                      Combine &combine, const saturate::Seeded &seeded, TargetPricing &prices,
                                      Labels &out) {
  if (left.empty() || right.empty()) {
    return {};
  }
  const auto pairs = math::SaturatingCount(left.size()) * right.size();
  const auto &context = prices.exact().context();
  auto offers = pairs;
  auto derivations = pairs;
  if (op == Op::add) {
    const auto isZero = [](const Label &label) { return label.price.zero; };
    MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(left.size()) + right.size()));
    const auto leftZeros = llvm::count_if(left, isZero);
    const auto rightZeros = llvm::count_if(right, isZero);
    offers = offers + math::SaturatingCount(leftZeros) * rightZeros;
    derivations = math::SaturatingCount(left.size() - leftZeros) * (right.size() - rightZeros);
  }
  // Include all pair visits, offers and the two child records of each new derivation.
  const auto minimumSteps = pairs + offers + derivations * (derivationSteps(prices) + 2);
  if (!context.fits_ops(minimumSteps * math::kStepOps, kEnumeratingReference)) {
    return chargeReferenceWork(context, minimumSteps);
  }
  const Stage stage{
      .cls = cls, .type = joinType(left.front().realization->type, right.front().realization->type, op), .op = op};
  for (const auto &a : left) {
    for (const auto &b : right) {
      MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
      const auto steps = std::max(a.componentSteps, b.componentSteps);
      if (op == Op::add && (a.price.zero || b.price.zero)) {
        if (b.price.zero) {
          MARBLE_RETURN_IF_ERROR(offer(prices, out, a.realization, steps));
        }
        if (a.price.zero) {
          MARBLE_RETURN_IF_ERROR(offer(prices, out, b.realization, steps));
        }
      } else {
        MARBLE_RETURN_IF_ERROR(
            offerCombination(combine, seeded, prices, out, stage, {a.realization, b.realization}, steps));
      }
    }
  }
  return {};
}

std::expected<void, math::Error> enumerateNode(const Selector &selector, Combine &combine,
                                               const saturate::Seeded &seeded, TargetPricing &prices,
                                               const ClassOffers &classes, saturate::ClassId cls,
                                               const saturate::ENode &node, Op op, Labels &out,
                                               const llvm::DenseSet<std::uint32_t> &within, std::size_t round) {
  const auto &context = prices.exact().context();
  llvm::SmallVector<Labels> operands;
  for (const auto child : node.children) {
    const auto canonical = selector.canonical(child);
    const auto found = classes.find(canonical);
    if (found == classes.end() || found->second.empty()) {
      return {};
    }
    const auto internal = within.contains(canonical);
    MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(found->second.size()) + 1));
    auto &options = operands.emplace_back();
    for (const Label &input : found->second) {
      if (!internal || input.componentSteps < round) {
        Label copy = input;
        copy.componentSteps = internal ? input.componentSteps + 1 : 0;
        options.push_back(std::move(copy));
      }
    }
  }
  const auto appendAtRound = [&](Labels &choices) -> std::expected<void, math::Error> {
    MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(choices.size())));
    for (Label &choice : choices) {
      if (choice.componentSteps == round) {
        out.push_back(std::move(choice));
      }
    }
    return {};
  };
  if (operands.size() == 1) {
    if (op != Op::scale && op != Op::sum && op != Op::dsum) {
      return appendAtRound(operands.front());
    }
    const Stage stage{.cls = cls, .type = seeded.terms->at(node.term).type, .op = op, .term = node.term};
    for (const auto &child : operands.front()) {
      if (child.componentSteps == round) {
        MARBLE_RETURN_IF_ERROR(offerCombination(combine, seeded, prices, out, stage, {child.realization}, round));
      }
    }
    return {};
  }
  struct Range {
    llvm::MutableArrayRef<Labels> operands;
    bool visited = false;
  };
  llvm::SmallVector<Range> pending{{.operands = operands}};
  llvm::SmallVector<Labels> built;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (part.operands.size() == 1) {
      built.push_back(std::move(part.operands.front()));
    } else if (!part.visited) {
      const auto middle = op == Op::add ? part.operands.size() / 2 : part.operands.size() - 1;
      pending.push_back({.operands = part.operands, .visited = true});
      pending.push_back({.operands = part.operands.drop_front(middle)});
      pending.push_back({.operands = part.operands.take_front(middle)});
    } else {
      const auto right = built.pop_back_val();
      const auto left = built.pop_back_val();
      MARBLE_RETURN_IF_ERROR(join(left, right, op, cls, combine, seeded, prices, built.emplace_back()));
    }
  }
  return appendAtRound(built.front());
}

// Walk the e-graph directly. Only the direct offers, the circuit operation builders, and the price definitions
// are shared with the indexed pass. Every complete derivation is priced without an intermediate keep set.
std::expected<Labels, math::Error> enumerate(const Selector &selector, Combine &combine, const saturate::Seeded &seeded,
                                             TargetPricing &prices) {
  const auto &context = prices.exact().context();
  const auto &graph = selector.graph();
  const auto root = selector.canonical(selector.root());
  llvm::DenseSet<std::uint32_t> reachable;
  MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
  llvm::SmallVector<saturate::ClassId> pending{selector.root()};
  while (!pending.empty()) {
    const auto cls = selector.canonical(pending.pop_back_val());
    if (!reachable.contains(cls)) {
      MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
      reachable.insert(cls);
      for (const auto id : graph.nodes(saturate::ClassId{cls})) {
        const auto &node = graph.node(id);
        if (!node.children.empty() && ordinary(seeded, node)) {
          MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(node.children.size())));
          llvm::append_range(pending, node.children);
        }
      }
    }
  }
  ClassOffers classes;
  llvm::DenseMap<std::uint32_t, llvm::SmallVector<RealizationRef>> written;
  for (const auto &[termClass, realization] : selector.writtenDerivations()) {
    MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
    written[termClass.second].push_back(realization);
  }
  bool hasCycle = false;
  for (const auto &component : graph.components()) {
    const bool cyclic = hasSelectionCycle(selector, seeded, component);
    llvm::DenseSet<std::uint32_t> within;
    for (const auto cls : component) {
      MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
      within.insert(cls.value);
    }
    struct Alternative {
      saturate::ClassId cls;
      saturate::NodeId id;
      Op op;
    };
    llvm::SmallVector<Alternative> repeated;
    for (const auto cls : component) {
      if (!reachable.contains(cls.value)) {
        continue;
      }
      hasCycle |= cyclic;
      MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
      Labels &out = classes[cls.value];
      llvm::DenseSet<const Realization *> seen;
      for (const auto &source : selector.offers(cls)) {
        if (seen.insert(source.get()).second) {
          MARBLE_RETURN_IF_ERROR(offer(prices, out, source));
        }
      }
      for (const auto id : graph.nodes(cls)) {
        const auto &node = graph.node(id);
        const auto op = ordinary(seeded, node);
        if (!op || node.children.empty()) {
          continue;
        }
        if (llvm::any_of(node.children, [&](auto child) { return within.contains(selector.canonical(child)); })) {
          MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context));
          repeated.push_back({.cls = cls, .id = id, .op = *op});
        } else {
          MARBLE_RETURN_IF_ERROR(
              enumerateNode(selector, combine, seeded, prices, classes, cls, node, *op, out, within, 0));
        }
      }
    }
    for (std::size_t round = 1; round <= cycleStepLimit(component.size()) && !repeated.empty(); ++round) {
      ClassOffers made;
      for (const auto &[cls, id, op] : repeated) {
        MARBLE_RETURN_IF_ERROR(enumerateNode(selector, combine, seeded, prices, classes, cls, graph.node(id), op,
                                             made[cls.value], within, round));
      }
      if (llvm::all_of(made, [](const auto &entry) { return entry.second.empty(); })) {
        break;
      }
      for (auto &[cls, offers] : made) {
        MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(offers.size())));
        classes[cls].append(std::make_move_iterator(offers.begin()), std::make_move_iterator(offers.end()));
      }
    }
    if (cyclic) {
      for (const auto cls : component) {
        if (reachable.contains(cls.value)) {
          for (const auto &realization : written[cls.value]) {
            MARBLE_RETURN_IF_ERROR(
                offer(prices, classes[cls.value], realization, cycleStepLimit(component.size()) + 1));
          }
        }
      }
      for (const auto cls : component) {
        const auto &offers = classes[cls.value];
        MARBLE_RETURN_IF_ERROR(chargeReferenceWork(context, math::SaturatingCount(offers.size())));
        for (const auto &offer : offers) {
          prices.noteCycleClass(*offer.realization, cls);
        }
      }
    }
  }
  if (hasCycle && !written[root].empty()) {
    for (const auto &realization : written[root]) {
      MARBLE_RETURN_IF_ERROR(offer(prices, classes[root], realization));
    }
  }
  return std::move(classes[root]);
}

std::expected<Labels, math::Error> allPairs(llvm::ArrayRef<Label> offers, TargetPricing &prices, bool fewestGates) {
  Labels kept;
  for (const auto [id, candidate] : llvm::enumerate(offers)) {
    bool covered = false;
    for (const auto [otherId, other] : llvm::enumerate(offers)) {
      if (otherId == id) {
        continue;
      }
      MARBLE_RETURN_IF_ERROR(prices.exact().context().spend_ops(math::SaturatingCount(math::kStepOps),
                                                                "checking exact selection reference offers"));
      if (prices.covers(other, candidate, true, fewestGates) &&
          (otherId < id || !prices.covers(candidate, other, true, fewestGates))) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      MARBLE_RETURN_IF_ERROR(chargeReferenceWork(prices.exact().context()));
      kept.push_back(candidate);
    }
  }
  return kept;
}

} // namespace

std::expected<void, math::Error> enumerateAndPublish(const Selector &selector, Combine &combine,
                                                     const saturate::Seeded &seeded, TargetPricing &prices,
                                                     compiler::ExactSelectionTarget &out) {
  MARBLE_TRY(offers, enumerate(selector, combine, seeded, prices));
  MARBLE_TRY(frontier, allPairs(offers, prices, false));
  MARBLE_TRY(gates, allPairs(offers, prices, true));
  return prices.publish(frontier, gates, out);
}

} // namespace marble::select::exact_selection
