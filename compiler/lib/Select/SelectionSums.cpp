// What the sum candidates share (Selection.h): a sum's summands through its nested sums, and a candidate for some of
// them joined to the others' by the sum combinator.

#include "Selection.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <tuple>

#include "Saturate/Coefficients.h"

namespace marble::select {

std::optional<std::vector<saturate::Summand>> Selector::summandClasses(saturate::ClassId c, const saturate::ENode &e) {
  // the summands, nested sums flattened: a class with a + node is its first one's operands', each class once with the
  // paths to it as its copies (a + a is a twice); a class met again on its own path is a cycle
  std::optional<saturate::Flattened> sum =
      saturate::flattenSum(*seeded_.graph, c, e,
                           [](saturate::ClassId) -> std::optional<saturate::ReadAs> { return saturate::ReadAs::open; });
  if (!sum || sum->cyclic) {
    return std::nullopt;
  }
  return std::move(sum->summands);
}

mlir::FailureOr<std::optional<std::vector<RealizationRef>>> Selector::othersOf(saturate::ClassId c, MatrixType type,
                                                                               llvm::ArrayRef<saturate::Summand> rest,
                                                                               llvm::ArrayRef<RealizationRef> wholes,
                                                                               const Frontier *complete) {
  // Summed by the combinator, pruned as they come, and each partial sum thinned to the class's budget, as the sum
  // combinator's are (SelectionNodes.cpp). Each partial sum is made once, keyed by its summands in their order: a
  // class's sum nodes and each operand's coupling ask for sums that share their first summands or repeat, so a sum
  // starts from the longest of its prefixes already summed. The key keeps their order rather than a canonical one: an
  // LCU's branch rotations make its costs depend on how its parts are grouped, and the orders the sum nodes hold are
  // groupings selection compares.
  std::vector<std::pair<std::uint32_t, math::Integer>> ids;
  ids.reserve(rest.size());
  for (const saturate::Summand &s : rest) {
    ids.emplace_back(seeded_.graph->find(s.k).value, s.copies);
  }
  const auto prefix = [&](std::size_t n) {
    return std::make_tuple(seeded_.graph->find(c).value, type.getAsOpaquePointer(),
                           std::vector(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n)));
  };
  std::vector<RealizationRef> others;
  std::size_t summed = ids.size();
  for (; summed > 0; --summed) {
    if (const auto found = others_.find(prefix(summed)); found != others_.end()) {
      others = found->second;
      break;
    }
  }
  // Branch and bound against the class's complete candidates (the frontier it is building; the caller's). A completion
  // is whole + P_(n−1) (withOthers), P_i = (⋯(s₀ + s₁) + ⋯) + s_i, but lcu drops a whole of α 0 by its form, and the
  // completion is then P_(n−1) itself, one control shallower and without the whole's branch qubit. So the tree bounded
  // is P_(n−1)'s alone, at depth 0: s₀ at n − 1, s_j at n − j, P_i at n − 1 − i. A whole adds its α, its gates and
  // ancillas, a control on every part and a branch qubit, each at least 0, so the bound holds whatever the whole, where
  // each whole's values are as a bound reads them (boundable: a completion of a whole open or past a budget is too, and
  // the frontier orders it otherwise). A partial sum of s₀ … s_i is left out where a candidate dominates every
  // completion of it (boundedOut). Pruned sets are no other caller's (a coupling's α is no sum of its parts'): not
  // kept.
  bool bounding = complete != nullptr && combine_.boundSums && !complete->empty() && ids.size() > 1 && !wholes.empty();
  if (bounding) {
    MARBLE_CHECK(readable, boundable(wholes));
    bounding = *readable;
  }
  std::optional<SumBounds> bounds;
  bool boundedAny = false; // a partial sum left out: the set is this caller's
  if (bounding) {
    std::vector<std::vector<RealizationRef>> scaledParts(ids.size());
    std::vector<const std::vector<RealizationRef> *> kids;
    std::vector<unsigned> depth;
    const auto n = static_cast<unsigned>(ids.size());
    for (std::size_t j = 0; j < ids.size(); ++j) {
      const saturate::ClassId k{ids[j].first};
      if (frontier(k).empty()) {
        return std::optional<std::vector<RealizationRef>>(); // a summand not priced yet (within a cycle)
      }
      kids.push_back(&frontier(k));
      if (const math::Integer &copies = ids[j].second; copies != 1) {
        MARBLE_CHECK(f, saturate::rationalFormula(*seeded_.build, copies));
        for (const RealizationRef &p : frontier(k)) {
          MARBLE_CHECK(sc, scale(combine_, c, p->type, *f, p));
          scaledParts[j].push_back(*std::move(sc));
        }
        kids.back() = &scaledParts[j];
      }
      depth.push_back(j == 0 ? n - 1 : n - static_cast<unsigned>(j));
    }
    MARBLE_CHECK(b, sumBounds(kids, type.getRows() == type.getCols(), depth));
    bounds = *std::move(b);
  }
  for (; summed < ids.size(); ++summed) {
    const saturate::ClassId k{ids[summed].first};
    if (frontier(k).empty()) {
      return std::optional<std::vector<RealizationRef>>(); // a summand not priced yet (within a cycle)
    }
    // its copies as one summand, its candidates scaled by them (a scale keeps dominance: the order of the class's)
    const std::vector<RealizationRef> *own = &frontier(k);
    std::vector<RealizationRef> scaled;
    if (const math::Integer &copies = ids[summed].second; copies != 1) {
      MARBLE_CHECK(f, saturate::rationalFormula(*seeded_.build, copies));
      for (const RealizationRef &p : *own) {
        MARBLE_CHECK(s, scale(combine_, c, p->type, *f, p));
        scaled.push_back(*std::move(s));
      }
      own = &scaled;
    }
    if (summed == 0) {
      others = *own;
    } else {
      JoinSet next;
      for (const RealizationRef &a : others) {
        for (const RealizationRef &b : *own) { // each pair priced where no member dominates it by its bounds
          const RealizationRef sum = lcu(combine_, c, type, a, b);
          MARBLE_CHECK(pruned, dominatedByBounds(next, sum));
          if (!*pruned) {
            MARBLE_CHECK_OK(keep(next, sum));
          }
        }
      }
      const auto narrow = [&](std::vector<RealizationRef> &set) -> mlir::LogicalResult {
        if (!bounds) {
          return mlir::success();
        }
        const auto depthOf = static_cast<unsigned>(ids.size() - 1 - summed);
        std::vector<RealizationRef> kept;
        for (RealizationRef &p : set) {
          MARBLE_CHECK(out, boundedOut(p, 0, summed + 1, depthOf, *bounds, complete->members()));
          boundedAny = boundedAny || *out;
          if (!*out) {
            kept.push_back(std::move(p));
          }
        }
        set = std::move(kept);
        return mlir::success();
      };
      MARBLE_CHECK(handed, handOn(std::move(next), c, narrow));
      others = *std::move(handed);
      if (bounds && others.empty()) { // every completion dominated: no candidate, not "no other summand" (withOthers)
        return std::optional<std::vector<RealizationRef>>();
      }
    }
    if (!boundedAny) {
      others_.emplace(prefix(summed + 1), others);
    }
  }
  return std::optional(std::move(others));
}

mlir::LogicalResult Selector::withOthers(saturate::ClassId c, MatrixType type, llvm::ArrayRef<RealizationRef> wholes,
                                         const std::optional<std::vector<RealizationRef>> &others, Frontier &out) {
  if (!others) {
    return mlir::success(); // no candidate (othersOf)
  }
  for (const RealizationRef &whole : wholes) {
    if (others->empty()) { // no other summand
      MARBLE_CHECK_OK(offer(c, out, whole));
      continue;
    }
    for (const RealizationRef &p : *others) {
      const RealizationRef sum = lcu(combine_, c, type, whole, p);
      MARBLE_CHECK(pruned, dominatedByBounds(out, sum));
      if (!*pruned) {
        MARBLE_CHECK_OK(offer(c, out, sum));
      }
    }
  }
  return mlir::success();
}

} // namespace marble::select
