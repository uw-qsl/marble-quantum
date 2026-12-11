#include "ExactSelectionBounds.h"

#include "llvm/ADT/Hashing.h"

namespace marble::select::exact_selection {

Price scaleFloor(TargetPricing &prices, const Stage &stage, Price floor) {
  if (stage.op == Op::scale || stage.op == Op::sum) {
    auto &exact = prices.exact();
    const auto factor = prices.factorAt(stage);
    floor.alpha = factor ? exact.mul_open(floor.alpha, *factor) : exact.number(math::Rational(0));
    floor.alphaCost = {};
    floor.alphaBounds = floor.alphaIsOpen ? std::nullopt : prices.boundsOf(floor.alpha);
    floor.positive &= factor && exact.is_zero(*factor) == math::Truth::no;
  }
  return floor;
}

void completeUse(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<OptionRequest> requests, Use &use,
                 const UseSource &source) {
  ++prices.work().useCompletions;
  if (source.bypass) {
    return;
  }
  const auto &parent = requests[source.parent];
  if (!source.sibling) {
    use.missing = parent.floor;
    return;
  }
  const auto &sibling = *requests[*source.sibling].floor;
  if (!use.missing) {
    use.missing = sibling;
    return;
  }
  const auto &stage = plan.stages[parent.stage];
  const auto width = stage.op == Op::add ? prices.lowerDataWidth(stage) : math::OpenInteger{};
  auto added = prices.joinFloor(sibling, *use.missing, stage.op, width);
  if (stage.op == Op::kron) {
    math::OpenIntegers counts(prices.exact());
    added.width = counts.sum(sibling.width, use.missing->width);
  }
  use.missing = std::move(added);
}

Price completedFloor(TargetPricing &prices, const Stage &alternative, const Use &use, const Price &floor) {
  if (!use.missing) {
    return floor;
  }
  return alternative.operands.size() == 1
             ? scaleFloor(prices, alternative, floor)
             : prices.joinFloor(floor, *use.missing, alternative.op, prices.lowerDataWidth(alternative));
}

namespace {

// Exactly the fields the next completion reads from its missing operands (joinFloor).
constexpr std::array completionCoordinates{&Price::cost,  &Price::t,     &Price::r,        &Price::cliffords,
                                           &Price::gates, &Price::width, &Price::ancillas, &Price::peak};

bool sameCompletion(const Use &a, const Use &b) {
  if (a.alternative != b.alternative || a.missing.has_value() != b.missing.has_value()) {
    return false;
  }
  if (!a.missing) {
    return true;
  }
  const auto &p = *a.missing;
  const auto &q = *b.missing;
  return p.alpha == q.alpha && p.positive == q.positive && p.efficient == q.efficient &&
         p.alphaIsOpen == q.alphaIsOpen &&
         llvm::all_of(completionCoordinates, [&](const auto coordinate) { return p.*coordinate == q.*coordinate; });
}

llvm::hash_code completionHash(math::OpenIntegers &counts, const Use &use) {
  if (!use.missing) {
    return llvm::hash_combine(use.alternative);
  }
  const auto &p = *use.missing;
  auto hash = llvm::hash_combine(use.alternative, p.alpha.value, p.positive, p.efficient, p.alphaIsOpen);
  for (const auto coordinate : completionCoordinates) {
    const auto &count = p.*coordinate;
    const auto *digits = count.written();
    hash = llvm::hash_combine(hash, digits != nullptr,
                              digits != nullptr ? digits->hash() : counts.expression(count).value);
  }
  return hash;
}

struct Completion {
  Use use;
  llvm::SmallVector<RequestId, 1> askers{};
  llvm::SmallVector<std::size_t, 1> parents{};
};

} // namespace

bool everyCompletedUse(TargetPricing &prices, const Plan &plan, llvm::ArrayRef<OptionRequest> requests,
                       RequestId request, llvm::function_ref<bool(const Use &)> check, const Use *alreadyChecked) {
  // A completion can reach multiple askers. Keep their requests in a shared graph and carry each distinct
  // missing-operand price through the shared portion once, whatever the number of paths to these askers.
  llvm::DenseMap<RequestId, llvm::SmallVector<std::size_t, 1>> completed;
  llvm::SmallVector<Completion, 0> all;
  llvm::SmallVector<std::pair<RequestId, std::size_t>> pending{{request, 0}};
  math::OpenIntegers counts(prices.exact());
  while (!pending.empty()) {
    auto &[current, next] = pending.back();
    const auto &entry = requests[current];
    const auto &sources = entry.useSources;
    if (next < sources.size()) {
      const auto &source = sources[next++];
      if (plan.stages[requests[source.parent].stage].op != Op::leaf && !completed.contains(source.parent)) {
        pending.emplace_back(source.parent, 0);
      }
      continue;
    }
    auto &result = completed[current];
    llvm::DenseMap<llvm::hash_code, llvm::SmallVector<std::size_t, 1>> distinct;
    const auto extend = [&](Use use, std::optional<std::size_t> parent) {
      auto &bucket = distinct[completionHash(counts, use)];
      const auto held = llvm::find_if(bucket, [&](std::size_t id) { return sameCompletion(all[id].use, use); });
      const auto id = held == bucket.end() ? all.size() : *held;
      const auto asker = use.asker;
      if (id == all.size()) {
        all.push_back({.use = std::move(use)});
        bucket.push_back(id);
        result.push_back(id);
      }
      if (parent) {
        all[id].parents.push_back(*parent);
      } else {
        all[id].askers.push_back(asker);
      }
    };
    for (const auto &source : sources) {
      if (plan.stages[requests[source.parent].stage].op == Op::leaf) {
        extend({.asker = source.parent, .alternative = entry.stage}, std::nullopt);
      } else {
        for (const auto parent : completed.find(source.parent)->second) {
          Use use = all[parent].use;
          completeUse(prices, plan, requests, use, source);
          extend(std::move(use), parent);
        }
      }
    }
    pending.pop_back();
  }
  for (const auto root : completed.find(request)->second) {
    Use use = all[root].use;
    llvm::DenseSet<std::size_t> visited;
    llvm::DenseSet<RequestId> askers;
    llvm::SmallVector<std::size_t> origins{root};
    while (!origins.empty()) {
      const auto id = origins.pop_back_val();
      if (!visited.insert(id).second) {
        continue;
      }
      const auto &completion = all[id];
      for (const auto asker : completion.askers) {
        if (askers.insert(asker).second) {
          use.asker = asker;
          if (alreadyChecked != nullptr && asker == alreadyChecked->asker && sameCompletion(use, *alreadyChecked)) {
            continue;
          }
          if (!check(use)) {
            return false;
          }
        }
      }
      llvm::append_range(origins, llvm::reverse(completion.parents));
    }
  }
  return true;
}

} // namespace marble::select::exact_selection
