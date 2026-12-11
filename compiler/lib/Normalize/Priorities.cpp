// Readers shared by the comprehension rules and their callers.

#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "RuleReads.h"
#include "marble/Support/Check.h"

namespace marble::normalize {

mlir::FailureOr<std::vector<SumFactor>> sumFactors(Queries &queries, const Term &comp, const Env &env,
                                                   llvm::ArrayRef<math::ExprId> factors) {
  std::vector<SumFactor> out;
  for (const math::ExprId f : factors) {
    MARBLE_CHECK(read, queries.reading(comp, env, f));
    MARBLE_CHECK(summands, queries.summands(f));
    out.push_back(SumFactor{.read = *read, .summands = summands->size()});
  }
  return out;
}

mlir::FailureOr<std::vector<std::uint32_t>> scaleFactorPositions(Queries &queries, const Term &comp, const Env &env,
                                                                 llvm::ArrayRef<math::ExprId> factors,
                                                                 math::Reading side) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0; i < factors.size(); ++i) {
    MARBLE_CHECK(read, queries.reading(comp, env, factors[i]));
    if (*read == side) {
      out.push_back(i);
    }
  }
  return out;
}

mlir::FailureOr<bool> hasScaleFactors(Queries &queries, const Term &comp, const Env &env,
                                      llvm::ArrayRef<math::ExprId> factors) {
  for (const math::Reading side : {math::Reading::row_only, math::Reading::column_only}) {
    mlir::FailureOr<std::vector<std::uint32_t>> taken = scaleFactorPositions(queries, comp, env, factors, side);
    if (mlir::failed(taken) || !taken->empty()) {
      return mlir::failed(taken) ? mlir::FailureOr<bool>() : true;
    }
  }
  return false;
}

mlir::FailureOr<bool> familyFirst(Queries &queries, TermId compId, const Env &env) {
  const auto &comp = queries.terms().at(compId);
  MARBLE_CHECK(factors, queries.factors(comp, env, comp.formula));
  for (const Family &family : env) { // a pin of any Σ's index that can come down to it (Family::reachable)
    if (!family.sum || !family.reachable || queries.isProbe(family.name)) {
      continue;
    }
    mlir::FailureOr<std::optional<Collapse>> plan = collapse(queries, comp, env, family.name, family.shape, *factors);
    if (mlir::failed(plan) || plan->has_value()) {
      return mlir::failed(plan) ? mlir::FailureOr<bool>() : true;
    }
  }
  if (env.empty() || !env.back().direct) {
    return false;
  }
  const Family &direct = env.back();
  mlir::FailureOr<bool> sinks = sinkingOn(queries, compId, env, *factors, direct.name, ScaleExtractionFirst::yes);
  if (mlir::failed(sinks) || *sinks || !queries.innerSumProduct()) {
    return sinks;
  }
  return familyProductOn(queries, comp, env, *factors, direct.name, direct.shape);
}

namespace {

template <class RuleClass>
mlir::FailureOr<bool> prerequisitesApply(RuleList<RuleClass>, Queries &queries, TermId term, const Env &env) {
  return declaration::detail::Waits<declaration::detail::ScheduledWaits<RuleClass>>::holds(queries, term, env,
                                                                                           Operands::readAsTheyStand);
}

// The inner-sum product's split of `factors` (the sum's own factors `own` and those beside it) for the sum's index
// `index` over `shape`. It applies where a factor of a (the row factors) and a factor of b (the others) each read the
// index and an axis, and no factor pins the index. A pinned index is pinned-sum collapse's; an index that one side's
// factors do not read (b's closed ones aside) is sum sinking's, since the factors that read it are one-sided or closed.
mlir::FailureOr<std::optional<Separation>> innerProduct(Queries &queries, const Term &comp, const Env &env,
                                                        llvm::ArrayRef<math::ExprId> factors,
                                                        llvm::ArrayRef<math::ExprId> own, std::string_view index,
                                                        ShapeType shape) {
  mlir::FailureOr<std::optional<Collapse>> plan = collapse(queries, comp, env, index, shape, own);
  mlir::FailureOr<std::optional<Separation>> split =
      mlir::failed(plan) ? mlir::FailureOr<std::optional<Separation>>() : separate(queries, comp, env, factors);
  if (mlir::failed(split) || plan->has_value() || !split->has_value()) {
    return mlir::failed(split) ? split : std::optional<Separation>();
  }
  const auto readsIndex = [&](llvm::ArrayRef<math::ExprId> side) -> mlir::FailureOr<bool> {
    for (const math::ExprId f : side) {
      MARBLE_CHECK(reads, queries.reads(comp, env, f));
      const auto axis = [&](const math::Axis &a) { return a.name == comp.row || a.name == comp.col; };
      if (std::ranges::any_of(*reads, axis) &&
          std::ranges::any_of(*reads, [&](const math::Axis &a) { return a.name == index; })) {
        return true;
      }
    }
    return false;
  };
  mlir::FailureOr<bool> a = readsIndex((*split)->row);
  MARBLE_CHECK(b, mlir::failed(a) ? a : readsIndex((*split)->column));
  return *a && *b ? *split : std::optional<Separation>();
}

} // namespace

mlir::FailureOr<bool> familyProductOn(Queries &queries, const Term &comp, const Env &env,
                                      llvm::ArrayRef<math::ExprId> factors, std::string_view name, ShapeType shape) {
  mlir::FailureOr<math::Reading> read = queries.reading(comp, env, comp.formula);
  if (mlir::failed(read) || *read != math::Reading::mixed) {
    return mlir::failed(read) ? mlir::FailureOr<bool>() : false;
  }
  mlir::FailureOr<std::optional<Separation>> split = innerProduct(queries, comp, env, factors, factors, name, shape);
  return mlir::failed(split) ? mlir::FailureOr<bool>() : split->has_value();
}

namespace {
// The positions of the factors that read the index `name`.
mlir::FailureOr<std::vector<std::uint32_t>> reading(Queries &queries, const Term &comp, const Env &env,
                                                    llvm::ArrayRef<math::ExprId> factors, std::string_view name) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t i = 0; i < factors.size(); ++i) {
    MARBLE_CHECK(reads, queries.reads(comp, env, factors[i]));
    if (std::ranges::any_of(*reads, [&](const math::Axis &a) { return a.name == name; })) {
      out.push_back(i);
    }
  }
  return out;
}

// The factors at `positions` (picked) or the others.
std::vector<math::ExprId> some(llvm::ArrayRef<math::ExprId> factors, llvm::ArrayRef<std::uint32_t> positions,
                               bool picked) {
  std::vector<math::ExprId> out;
  auto next = positions.begin();
  for (std::uint32_t i = 0; i < factors.size(); ++i) {
    const bool selected = next != positions.end() && *next == i;
    if (selected) {
      ++next;
    }
    if (selected == picked) {
      out.push_back(factors[i]);
    }
  }
  return out;
}
} // namespace

mlir::FailureOr<bool> sinkingOn(Queries &queries, TermId compId, const Env &env, llvm::ArrayRef<math::ExprId> factors,
                                std::string_view name, ScaleExtractionFirst weights) {
  const auto &comp = queries.terms().at(compId);
  mlir::FailureOr<std::vector<std::uint32_t>> positions = reading(queries, comp, env, factors, name);
  if (mlir::failed(positions) || positions->empty()) {
    return mlir::failed(positions) ? mlir::FailureOr<bool>() : false;
  }
  // Scale extraction goes first where it takes a factor that does not read the index, so that the scale constant
  // extraction makes of Σx. g sits on what scale extraction leaves, whichever of the two runs first.
  if (weights == ScaleExtractionFirst::yes) {
    MARBLE_CHECK(diagonal, queries.isDiagonal(comp, env));
    if (!*diagonal) {
      for (const math::ExprId factor : some(factors, *positions, false)) {
        MARBLE_CHECK(side, queries.reading(comp, env, factor));
        if (*side != math::Reading::row_only && *side != math::Reading::column_only) {
          continue;
        }
        MARBLE_CHECK(mustWait, prerequisitesApply(ScaleExtractionRules{}, queries, compId, env));
        if (!*mustWait) {
          return false;
        }
        break; // The precedence is the same for any other factor scale extraction could take.
      }
    }
  }
  FormulaBuilder make(queries);
  mlir::FailureOr<math::ExprId> g = make.product(some(factors, *positions, true));
  mlir::FailureOr<math::Reading> read =
      mlir::failed(g) ? mlir::FailureOr<math::Reading>() : queries.reading(comp, env, *g);
  MARBLE_CHECK_OK(read);
  return *read != math::Reading::mixed;
}

} // namespace marble::normalize
